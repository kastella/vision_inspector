"""
app/training/mlx_trainer.py
MLX 기반 분류 학습 백엔드 — Apple Silicon 전용

ultralytics(PyTorch MPS) 대비 Metal GPU 직접 활용으로
Apple Silicon에서 GPU 사용률 85~95% 달성.
TrainWorker 와 동일한 Signal 인터페이스를 유지하므로
training_page.py 에서 교체 없이 선택 가능.

출력: {project}/{name}/weights/best.npz  (mlx 가중치)
"""
from __future__ import annotations
import logging
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)

_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ──────────────────────────────────────────────
# 가용성 체크
# ──────────────────────────────────────────────
def mlx_available() -> bool:
    try:
        import mlx.core   # noqa
        import mlx.nn     # noqa
        return True
    except ImportError:
        return False


# ──────────────────────────────────────────────
# 모델 (NHWC — MLX 기본 포맷)
# ──────────────────────────────────────────────
def _build_model(num_classes: int):
    """경량 CNN 분류기 — depthwise separable conv 스택"""
    import mlx.nn as nn

    class _DWBlock(nn.Module):
        """Depthwise-separable conv block"""
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()
            self.dw  = nn.Conv2d(in_ch, in_ch,  3, stride=stride, padding=1, groups=in_ch)
            self.pw  = nn.Conv2d(in_ch, out_ch, 1)
            self.bn  = nn.BatchNorm(out_ch)

        def __call__(self, x):
            return nn.relu(self.bn(self.pw(self.dw(x))))

    class _Stem(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 32, 3, stride=2, padding=1)
            self.bn   = nn.BatchNorm(32)

        def __call__(self, x):
            return nn.relu(self.bn(self.conv(x)))

    class MlxNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = _Stem()
            self.b1   = _DWBlock(32, 64,  stride=2)
            self.b2   = _DWBlock(64, 128, stride=2)
            self.b3   = _DWBlock(128, 256, stride=2)
            self.b4   = _DWBlock(256, 512, stride=2)
            self.head = nn.Linear(512, num_classes)

        def __call__(self, x):
            x = self.stem(x)
            x = self.b1(x)
            x = self.b2(x)
            x = self.b3(x)
            x = self.b4(x)
            x = x.mean(axis=(1, 2))  # global average pool → (N, 512)
            return self.head(x)

    return MlxNet()


# ──────────────────────────────────────────────
# 데이터 로더
# ──────────────────────────────────────────────
def _load_split(
    split_dir: Path,
    classes: list[str],
    imgsz: int,
    emit_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """split_dir/classname/image.*  →  (x: float32 NHWC, y: int32)"""
    import cv2
    cls_index = {c: i for i, c in enumerate(classes)}
    images: list[np.ndarray] = []
    labels: list[int] = []

    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_id = cls_index.get(cls_dir.name)
        if cls_id is None:
            continue
        files = sorted(p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in _EXTS)
        for img_p in files:
            try:
                data = np.frombuffer(img_p.read_bytes(), dtype=np.uint8)
                img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img)
                labels.append(cls_id)
            except Exception:
                pass
        if emit_fn:
            emit_fn(f"  [{cls_dir.name}] {len([l for l in labels if l == cls_id])}장")

    if not images:
        return (
            np.empty((0, imgsz, imgsz, 3), dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )
    x = np.array(images, dtype=np.float32) / 255.0  # 0~1 정규화
    y = np.array(labels, dtype=np.int32)
    return x, y


# ──────────────────────────────────────────────
# 학습 워커
# ──────────────────────────────────────────────
class MlxTrainWorker(QObject):
    """
    TrainWorker 와 동일한 Signal 인터페이스.
    QThread 에 옮겨서 run() 호출.
    pause/resume 은 threading.Event 로 구현
    (in-process 이므로 SIGSTOP 불필요).
    """
    line_out   = Signal(str)
    col_header = Signal(str)
    progress   = Signal(int)
    epoch_done = Signal(int, float, float)
    finished   = Signal(str)
    error      = Signal(str)

    def __init__(self, cfg, parent=None):   # cfg: TrainConfig
        super().__init__(parent)
        self.cfg = cfg
        self._stop_flag   = False
        self._pause_event = threading.Event()
        self._pause_event.set()   # 시작 시 비일시정지 상태

    # ── 제어 ────────────────────────────────────
    def stop(self):
        self._stop_flag = True
        self._pause_event.set()    # 일시정지 중이라면 해제 후 종료

    def pause(self):
        self._pause_event.clear()
        self.line_out.emit("\n[일시정지] 현재 에포크 완료 후 일시정지됩니다.")

    def resume(self):
        self._pause_event.set()
        self.line_out.emit("\n[재개] 학습을 재개합니다.")

    # ── 메인 학습 루프 ───────────────────────────
    def run(self):
        if not mlx_available():
            self.error.emit(
                "MLX 가 설치되어 있지 않습니다.\n"
                "아래 명령어로 설치하세요:\n\n"
                "  pip install mlx"
            )
            return

        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        cfg = self.cfg

        # ── 컬럼 헤더 ──
        SEP = "─" * 76
        self.col_header.emit("\n".join([
            SEP,
            f"  {'에포크':<12}{'학습 손실':<16}{'학습 정확도':<16}{'검증 정확도':<14}{'시간(s)':<8}",
            SEP,
        ]))

        # ── 데이터셋 경로 ──
        ds_root = Path(cfg.dataset_yaml)
        if not ds_root.is_dir():
            self.error.emit(f"데이터셋 폴더를 찾을 수 없습니다: {ds_root}")
            return

        train_dir = ds_root / "train"
        val_dir   = ds_root / "val"
        if not train_dir.is_dir():
            train_dir = ds_root
            val_dir   = None
        if val_dir and not val_dir.is_dir():
            val_dir = None

        # ── 클래스 목록 ──
        classes = cfg.classes or sorted(
            d.name for d in train_dir.iterdir() if d.is_dir()
        )
        if not classes:
            self.error.emit("클래스 폴더를 찾을 수 없습니다.")
            return

        num_classes = len(classes)
        self.line_out.emit(f"[MLX] 클래스 {num_classes}개: {', '.join(classes)}")

        # ── 이미지 로드 ──
        self.line_out.emit("학습 이미지 로딩 중...")
        x_train, y_train = _load_split(train_dir, classes, cfg.imgsz, self.line_out.emit)
        self.line_out.emit(f"  → 학습 샘플 합계: {len(x_train)}개")

        x_val = y_val = None
        if val_dir:
            self.line_out.emit("검증 이미지 로딩 중...")
            x_val, y_val = _load_split(val_dir, classes, cfg.imgsz, self.line_out.emit)
            self.line_out.emit(f"  → 검증 샘플 합계: {len(x_val)}개")

        if len(x_train) == 0:
            self.error.emit("학습 이미지를 찾을 수 없습니다.")
            return

        # ── 모델·옵티마이저 ──
        model = _build_model(num_classes)
        mx.eval(model.parameters())

        lr = 1e-3
        if cfg.optimizer in ("AdamW", "auto"):
            optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
        elif cfg.optimizer == "SGD":
            optimizer = optim.SGD(learning_rate=lr, momentum=0.9)
        else:
            optimizer = optim.Adam(learning_rate=lr)

        # ── 손실+그래디언트 함수 ──
        def _loss(mdl, x, y):
            return nn.losses.cross_entropy(mdl(x), y).mean()

        loss_and_grad = nn.value_and_grad(model, _loss)

        # ── 출력 경로 ──
        save_dir = Path(cfg.project) / cfg.name / "weights"
        save_dir.mkdir(parents=True, exist_ok=True)
        best_npz = str(save_dir / "best.npz")

        self.line_out.emit(f"저장 경로: {best_npz}\n")

        batch_size  = cfg.batch if cfg.batch > 0 else 32
        n_train     = len(x_train)
        best_score  = -1.0
        best_epoch  = 0
        patience_cnt = 0

        # ── 에포크 루프 ──
        for epoch in range(1, cfg.epochs + 1):
            if self._stop_flag:
                self.line_out.emit("\n[중단] 학습이 중단되었습니다.")
                break

            # 일시정지 대기
            self._pause_event.wait()
            if self._stop_flag:
                break

            t0 = time.time()

            # 셔플
            perm  = np.random.permutation(n_train)
            x_sh  = x_train[perm]
            y_sh  = y_train[perm]

            total_loss = 0.0
            n_batches  = 0
            correct    = 0

            for i in range(0, n_train, batch_size):
                xb = mx.array(x_sh[i : i + batch_size])
                yb = mx.array(y_sh[i : i + batch_size])

                loss_val, grads = loss_and_grad(model, xb, yb)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)

                total_loss += float(loss_val)
                preds       = mx.argmax(model(xb), axis=1)
                correct    += int((preds == yb).sum())
                n_batches  += 1

            avg_loss  = total_loss / max(n_batches, 1)
            train_acc = correct / n_train

            # 검증 정확도
            val_acc = 0.0
            if x_val is not None and len(x_val) > 0:
                xv      = mx.array(x_val)
                yv      = mx.array(y_val)
                preds_v = mx.argmax(model(xv), axis=1)
                val_acc = float((preds_v == yv).sum()) / len(y_val)
                mx.eval(preds_v)

            elapsed = time.time() - t0

            row = (
                f"  {epoch}/{cfg.epochs:<10}"
                f"{avg_loss:<16.4f}"
                f"{train_acc:<16.3%}"
                f"{val_acc:<14.3%}"
                f"{elapsed:<8.1f}"
            )
            self.line_out.emit(row)

            pct = int(epoch / cfg.epochs * 100)
            self.progress.emit(pct)
            self.epoch_done.emit(epoch, avg_loss, 0.0)

            # best 저장 (val 우선, 없으면 train 정확도)
            score = val_acc if x_val is not None else train_acc
            if score > best_score:
                best_score = score
                best_epoch = epoch
                model.save_weights(best_npz)
                patience_cnt = 0
            else:
                patience_cnt += 1
                if cfg.patience > 0 and patience_cnt >= cfg.patience:
                    self.line_out.emit(
                        f"\n[Early Stop] {cfg.patience} 에포크 개선 없음 → 조기 종료"
                    )
                    break

        self.line_out.emit(
            f"\n{'─'*60}\n"
            f"[완료] best epoch={best_epoch}  score={best_score:.3%}\n"
            f"best.npz → {best_npz}"
        )
        self.finished.emit(best_npz)
