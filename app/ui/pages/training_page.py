"""
app/ui/pages/training_page.py
딥러닝 학습 탭

구성:
  왼쪽  — 태스크·데이터셋·모델·하이퍼파라미터 설정
  오른쪽 — 데이터셋 샘플 이미지 그리드 + 진행 바 + 실시간 터미널
"""
from __future__ import annotations
import logging
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, QPoint, QEvent
from PySide6.QtGui import (
    QPixmap, QImage, QFont, QColor, QPainter, QPen, QKeySequence,
)
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QGridLayout,
    QLabel, QLineEdit, QSpinBox, QComboBox, QCheckBox,
    QPushButton, QTextEdit, QProgressBar, QFileDialog,
    QGroupBox, QSplitter, QMessageBox, QScrollArea, QApplication,
)

from app.training.trainer import TrainConfig, TrainWorker, export_to_onnx, ultralytics_available
from app.training.mlx_trainer import MlxTrainWorker, mlx_available
from app.core.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

_CLASSIFY_MODELS = [
    "yolov8n-cls", "yolov8s-cls", "yolov8m-cls", "yolov8l-cls", "yolov8x-cls",
    "yolo11n-cls", "yolo11s-cls", "yolo11m-cls", "yolo11l-cls", "yolo11x-cls",
]
_DETECT_MODELS = [
    "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
    "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
]


def _cv2_imread_thumb(path: Path, size: int = 120):
    """한글 경로 대응 + 섬네일 리사이즈. size=0이면 원본 크기 반환."""
    import cv2
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        if size > 0:
            h, w  = img.shape[:2]
            scale = size / max(h, w)
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)),
                                 interpolation=cv2.INTER_AREA)
        return img
    except Exception:
        return None


def _to_pixmap(img: np.ndarray) -> QPixmap:
    h, w = img.shape[:2]
    rgb  = img[:, :, ::-1].copy()
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


# ── 전체화면 이미지 뷰어 ──────────────────────────
class FullScreenViewer(QWidget):
    """
    반투명 오버레이 전체화면 이미지 뷰어.
    - 드래그: 패닝   /  스크롤·핀치: 줌인아웃
    - 더블클릭 or Esc: 닫기
    - ←↑: 이전 샘플   /  →↓: 다음 샘플
    """

    def __init__(self, samples: list[tuple[str, Path]], index: int, parent=None):
        super().__init__(parent, Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet("background: rgba(0,0,0,210);")
        self.setFocusPolicy(Qt.StrongFocus)
        self.grabGesture(Qt.GestureType.PinchGesture)

        self._samples = samples   # list of (class_name, Path)
        self._idx     = index

        self._pixmap_orig: Optional[QPixmap] = None
        self._orig_w = 1;  self._orig_h = 1
        self._zoom   = 1.0
        self._pan    = QPoint(0, 0)
        self._pan_start: Optional[QPoint] = None
        self._pan_base  = QPoint(0, 0)

        # 전체 화면 크기로
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        self.showFullScreen()

        self._load_current()

    # ── 샘플 로드 ────────────────────────────────
    def _load_current(self):
        cls_name, img_path = self._samples[self._idx]
        img = _cv2_imread_thumb(img_path, 0)  # 원본 크기
        if img is None:
            self._pixmap_orig = None
            self.update()
            return
        h, w = img.shape[:2]
        self._orig_w, self._orig_h = w, h
        rgb  = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self._pixmap_orig = QPixmap.fromImage(qimg)
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        self.update()

    def _go(self, delta: int):
        self._idx = (self._idx + delta) % len(self._samples)
        self._load_current()

    # ── 이벤트 ───────────────────────────────────
    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Escape,):
            self.close()
        elif e.key() in (Qt.Key_Left, Qt.Key_Up):
            self._go(-1)
        elif e.key() in (Qt.Key_Right, Qt.Key_Down):
            self._go(1)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.close()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pan_start = e.position().toPoint()
            self._pan_base  = QPoint(self._pan)
            self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._pan_start and e.buttons() & Qt.LeftButton:
            self.setCursor(Qt.ClosedHandCursor)
            self._pan = self._pan_base + (e.position().toPoint() - self._pan_start)
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)

    def wheelEvent(self, e):
        delta = e.angleDelta().y()
        if delta != 0:
            self._apply_zoom(1.15 if delta > 0 else 1 / 1.15,
                             e.position().toPoint())

    def event(self, e):
        if e.type() == QEvent.Type.Gesture:
            gesture = e.gesture(Qt.GestureType.PinchGesture)
            if gesture:
                factor = gesture.scaleFactor()
                if factor and factor != 1.0:
                    center = self.mapFromGlobal(
                        gesture.centerPoint().toPoint()
                    )
                    self._apply_zoom(factor, center)
                return True
        if e.type() == QEvent.Type.NativeGesture:
            try:
                from PySide6.QtCore import Qt as _Qt
                if e.gestureType() == _Qt.NativeGestureType.ZoomNativeGesture:
                    self._apply_zoom(1.0 + e.value(), e.position().toPoint())
                    return True
            except Exception:
                pass
        return super().event(e)

    def _apply_zoom(self, factor: float, pos: QPoint):
        if self._pixmap_orig is None:
            return
        fw = self.width()  / self._orig_w if self._orig_w else 1.0
        fh = self.height() / self._orig_h if self._orig_h else 1.0
        base_scale = min(fw, fh)

        new_zoom  = max(0.2, min(30.0, self._zoom * factor))
        old_scale = base_scale * self._zoom
        new_scale = base_scale * new_zoom

        cx = (self.width()  - int(self._orig_w * old_scale)) // 2 + self._pan.x()
        cy = (self.height() - int(self._orig_h * old_scale)) // 2 + self._pan.y()
        img_x = (pos.x() - cx) / old_scale
        img_y = (pos.y() - cy) / old_scale

        ncx = pos.x() - int(img_x * new_scale)
        ncy = pos.y() - int(img_y * new_scale)
        nw2 = int(self._orig_w * new_scale)
        nh2 = int(self._orig_h * new_scale)
        self._pan  = QPoint(
            ncx - (self.width()  - nw2) // 2,
            ncy - (self.height() - nh2) // 2,
        )
        self._zoom = new_zoom
        self.update()

    # ── 렌더링 ───────────────────────────────────
    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        # 배경
        painter.fillRect(self.rect(), QColor(0, 0, 0, 210))

        if self._pixmap_orig is None:
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignCenter, "이미지 로드 실패")
            return

        fw = self.width()  / self._orig_w
        fh = self.height() / self._orig_h
        scale = min(fw, fh) * self._zoom
        sw = max(1, int(self._orig_w * scale))
        sh = max(1, int(self._orig_h * scale))
        ox = (self.width()  - sw) // 2 + self._pan.x()
        oy = (self.height() - sh) // 2 + self._pan.y()

        pix = self._pixmap_orig.scaled(
            sw, sh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )
        painter.drawPixmap(ox, oy, pix)

        # HUD: 클래스명 + 인덱스
        cls_name, img_path = self._samples[self._idx]
        hud = f"{cls_name}   {self._idx + 1} / {len(self._samples)}   {img_path.name}"
        painter.setFont(QFont("Arial", 13, QFont.Bold))
        fm   = painter.fontMetrics()
        rect = fm.boundingRect(hud).adjusted(-12, -6, 12, 6)
        rect.moveTopLeft(QPoint(16, 16))
        painter.fillRect(rect, QColor(0, 0, 0, 160))
        painter.setPen(QColor(200, 200, 255))
        painter.drawText(rect, Qt.AlignCenter, hud)

        # 힌트
        hint = "←→↑↓ 이동   |   스크롤/핀치 줌   |   더블클릭·Esc 닫기"
        painter.setFont(QFont("Arial", 10))
        fm2  = painter.fontMetrics()
        r2   = fm2.boundingRect(hint).adjusted(-10, -4, 10, 4)
        r2.moveBottomRight(QPoint(self.width() - 16, self.height() - 16))
        painter.fillRect(r2, QColor(0, 0, 0, 140))
        painter.setPen(QColor(160, 160, 160))
        painter.drawText(r2, Qt.AlignCenter, hint)


# ── 섬네일 그리드 ────────────────────────────────
class SampleGrid(QWidget):
    """
    데이터셋 폴더에서 클래스별 샘플을 1행 1클래스로 표시.
    열 0: 클래스 이름 + 이미지 수  /  열 1~IMGS_PER_CLS: 섬네일
    """
    THUMB        = 88
    IMGS_PER_CLS = 6   # 클래스당 최대 섬네일 수
    MAX_CLASSES  = 8   # 표시할 최대 클래스 수

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grid   = QGridLayout(self)
        self._grid.setSpacing(4)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setColumnStretch(0, 0)
        self._all_samples: list[tuple[str, Path]] = []  # 전체 샘플 (뷰어 내비용)
        self._viewer: Optional[FullScreenViewer] = None

    def load_dataset(self, dataset_root: Path):
        """train/ 또는 dataset_root 아래 클래스 폴더를 탐색해 샘플 표시"""
        self._clear()
        self._all_samples = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        train_dir = dataset_root / "train"
        src = train_dir if train_dir.is_dir() else dataset_root

        cls_dirs = sorted(d for d in src.iterdir() if d.is_dir())
        cls_dirs = cls_dirs[: self.MAX_CLASSES]

        for row, cls_dir in enumerate(cls_dirs):
            imgs = sorted(
                p for p in cls_dir.iterdir() if p.suffix.lower() in exts
            )
            total = len(imgs)
            # 전체 샘플 목록 (방향키 내비용)
            for p in imgs:
                self._all_samples.append((cls_dir.name, p))

            samples = imgs[: self.IMGS_PER_CLS]

            # 0열: 클래스 라벨
            lbl = QLabel(f"{cls_dir.name}\n{total}장")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedWidth(72)
            lbl.setStyleSheet(
                "color:#aaa9fc; font-size:11px; font-weight:600;"
                "background:#1a1a2e; border:1px solid #444; border-radius:4px; padding:4px;"
            )
            self._grid.addWidget(lbl, row, 0)

            # 1~N열: 섬네일
            for col, img_p in enumerate(samples, start=1):
                thumb = self._make_thumb(cls_dir.name, img_p)
                self._grid.addWidget(thumb, row, col)

    def _make_thumb(self, cls_name: str, img_path: Path) -> QLabel:
        lbl = QLabel()
        lbl.setFixedSize(self.THUMB, self.THUMB)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(
            "background:#1a1a2e; border:1px solid #333; border-radius:2px;"
            "QLabel:hover { border:1px solid #888; }"
        )
        lbl.setCursor(Qt.PointingHandCursor)
        img = _cv2_imread_thumb(img_path, self.THUMB)
        if img is not None:
            pix = _to_pixmap(img).scaled(
                self.THUMB, self.THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            lbl.setPixmap(pix)
            lbl.setToolTip(img_path.name)
        else:
            lbl.setText("?")

        # 더블클릭 → 전체화면 뷰어
        def _on_dbl(ev, _cls=cls_name, _p=img_path):
            if ev.button() == Qt.LeftButton:
                try:
                    idx = self._all_samples.index((_cls, _p))
                except ValueError:
                    idx = 0
                self._open_viewer(idx)

        lbl.mouseDoubleClickEvent = _on_dbl
        return lbl

    def _open_viewer(self, idx: int):
        if not self._all_samples:
            return
        if self._viewer and not self._viewer.isHidden():
            self._viewer.close()
        self._viewer = FullScreenViewer(self._all_samples, idx)
        self._viewer.show()

    def _clear(self):
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()


# ── 학습 탭 메인 위젯 ────────────────────────────
class TrainingPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread:  QThread      | None = None
        self._worker:  TrainWorker  | None = None
        self._best_pt: str = ""
        self._dataset_root: Path | None = None
        self._build_ui()

    # ── UI 구성 ──────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([400, 860])
        root.addWidget(splitter, stretch=1)

        # 전체 하단 진행 바
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFormat("대기 중")
        self._progress.setFixedHeight(24)
        self._progress.setStyleSheet(
            "QProgressBar {"
            "  border:none; background:#161b22; color:#c9d1d9;"
            "  text-align:center; font-size:12px;"
            "}"
            "QProgressBar::chunk { background:#2a5298; }"
        )
        root.addWidget(self._progress)

    # ── 왼쪽 패널 ────────────────────────────────
    def _build_left_panel(self) -> QWidget:
        w = QWidget()
        w.setMaximumWidth(440)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        if not ultralytics_available():
            warn = QLabel("⚠  ultralytics 미설치\n\npip install ultralytics")
            warn.setStyleSheet(
                "color:#ffb347; background:#2a1a00; padding:10px; border-radius:6px;"
            )
            warn.setWordWrap(True)
            layout.addWidget(warn)

        # ── 태스크 ──────────────────────────────
        task_group = QGroupBox("태스크")
        task_lay   = QFormLayout(task_group)
        self._task_combo = QComboBox()
        self._task_combo.addItems(["classify  (분류)", "detect  (감지)"])
        self._task_combo.currentIndexChanged.connect(self._on_task_changed)
        task_lay.addRow("유형:", self._task_combo)
        layout.addWidget(task_group)

        # ── 데이터셋 ─────────────────────────────
        ds_group  = QGroupBox("데이터셋")
        ds_layout = QFormLayout(ds_group)

        # 폴더 선택 (YOLO classify는 폴더 직접 지정)
        self._ds_edit = QLineEdit()
        self._ds_edit.setPlaceholderText("데이터셋 폴더 (train/val/클래스명/이미지)")
        btn_ds = QPushButton("찾기")
        btn_ds.setFixedWidth(50)
        btn_ds.clicked.connect(self._browse_dataset)
        ds_row = QHBoxLayout()
        ds_row.addWidget(self._ds_edit)
        ds_row.addWidget(btn_ds)
        ds_layout.addRow("데이터셋:", ds_row)

        # 클래스 (자동 로드, 읽기전용)
        self._classes_label = QLabel("—")
        self._classes_label.setStyleSheet(
            "color:#c9d1d9; background:#161b22; padding:4px; border-radius:4px;"
        )
        self._classes_label.setWordWrap(True)
        ds_layout.addRow("클래스:", self._classes_label)

        layout.addWidget(ds_group)

        # ── 모델 ────────────────────────────────
        model_group  = QGroupBox("모델")
        model_layout = QFormLayout(model_group)

        self._model_combo = QComboBox()
        self._model_combo.addItems(_CLASSIFY_MODELS)
        model_layout.addRow("아키텍처:", self._model_combo)

        # ── 학습 백엔드 ──────────────────────────
        self._backend_combo = QComboBox()
        self._backend_combo.addItem("ultralytics  (YOLOv8/v11)")
        import sys, platform as _platform
        _is_apple_silicon = (sys.platform == "darwin" and _platform.machine() == "arm64")
        if _is_apple_silicon:
            if mlx_available():
                self._backend_combo.addItem("MLX  (Apple Silicon · Metal 직접 사용)")
            else:
                self._backend_combo.addItem("MLX  ⚠ pip install mlx 필요")
        self._backend_combo.setToolTip(
            "ultralytics: YOLOv8/v11 아키텍처, 크로스 플랫폼\n"
            "MLX: Apple Silicon 전용, Metal GPU 직접 사용 (GPU 사용률 85~95%)"
        )
        self._backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        model_layout.addRow("학습 백엔드:", self._backend_combo)

        self._weights_edit = QLineEdit()
        self._weights_edit.setPlaceholderText("커스텀 .pt  (비워두면 사전학습 모델 사용)")
        btn_w = QPushButton("찾기")
        btn_w.setFixedWidth(50)
        btn_w.clicked.connect(self._browse_weights)
        w_row = QHBoxLayout()
        w_row.addWidget(self._weights_edit)
        w_row.addWidget(btn_w)
        model_layout.addRow("가중치:", w_row)

        layout.addWidget(model_group)

        # ── 하이퍼파라미터 ───────────────────────
        hp_group  = QGroupBox("하이퍼파라미터")
        hp_grid   = QGridLayout(hp_group)
        hp_grid.setSpacing(6)
        hp_grid.setColumnStretch(1, 1)
        hp_grid.setColumnStretch(3, 1)

        import os

        self._epochs_spin = QSpinBox()
        self._epochs_spin.setRange(1, 10000)
        self._epochs_spin.setValue(100)

        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(-1, 4096)   # -1 = 자동
        self._batch_spin.setValue(-1)
        self._batch_spin.setToolTip(
            "-1: ultralytics가 메모리에 맞는 최대 배치 자동 선택 (권장)\n"
            "직접 입력 시 GPU 메모리 초과 주의"
        )

        self._imgsz_spin = QSpinBox()
        self._imgsz_spin.setRange(32, 4096)
        self._imgsz_spin.setSingleStep(32)
        self._imgsz_spin.setValue(224)

        self._device_combo = QComboBox()
        self._device_combo.addItems(["auto", "cpu", "mps", "cuda", "0", "1"])
        self._device_combo.currentTextChanged.connect(self._on_device_changed)

        self._patience_spin = QSpinBox()
        self._patience_spin.setRange(1, 1000)
        self._patience_spin.setValue(50)

        self._workers_spin = QSpinBox()
        self._workers_spin.setRange(0, 32)
        self._workers_spin.setValue(min(8, os.cpu_count() or 4))
        self._workers_spin.setToolTip(
            "데이터 로딩 CPU 워커 수.\n"
            "GPU 대기(로드율 저하) 시 늘리세요. (권장: CPU 코어 수의 절반~전체)"
        )

        self._cache_combo = QComboBox()
        self._cache_combo.addItems(["없음", "ram", "disk"])
        self._cache_combo.setCurrentIndex(1)
        self._cache_combo.setToolTip(
            "ram: 데이터셋 전체를 메모리에 적재 (Apple Silicon 128GB 권장)\n"
            "disk: 전처리 결과를 디스크에 캐시\n"
            "없음: 매 에포크마다 디스크에서 읽음 (느림)"
        )

        self._optimizer_combo = QComboBox()
        self._optimizer_combo.addItems(["AdamW", "Adam", "SGD", "auto"])
        self._optimizer_combo.setCurrentText("AdamW")
        self._optimizer_combo.setToolTip("AdamW: MPS 권장 / SGD: CUDA에서 빠름")

        self._amp_check = QCheckBox("AMP")
        self._amp_check.setChecked(False)
        self._amp_check.setToolTip(
            "MPS(Apple Silicon)에서는 끄는 것이 안정적.\n"
            "CUDA에서는 켜면 속도 향상."
        )

        def _lbl(text):
            l = QLabel(text)
            l.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            return l

        # 행 0
        hp_grid.addWidget(_lbl("에포크:"),     0, 0)
        hp_grid.addWidget(self._epochs_spin,   0, 1)
        hp_grid.addWidget(_lbl("배치 크기:"),  0, 2)
        hp_grid.addWidget(self._batch_spin,    0, 3)
        # 행 1
        hp_grid.addWidget(_lbl("이미지 크기:"),1, 0)
        hp_grid.addWidget(self._imgsz_spin,    1, 1)
        hp_grid.addWidget(_lbl("디바이스:"),   1, 2)
        hp_grid.addWidget(self._device_combo,  1, 3)
        # 행 2
        hp_grid.addWidget(_lbl("데이터 워커:"),2, 0)
        hp_grid.addWidget(self._workers_spin,  2, 1)
        hp_grid.addWidget(_lbl("데이터 캐시:"),2, 2)
        hp_grid.addWidget(self._cache_combo,   2, 3)
        # 행 3
        hp_grid.addWidget(_lbl("Early Stop:"), 3, 0)
        hp_grid.addWidget(self._patience_spin, 3, 1)
        hp_grid.addWidget(_lbl("옵티마이저:"),  3, 2)
        hp_grid.addWidget(self._optimizer_combo, 3, 3)
        # 행 4
        hp_grid.addWidget(self._amp_check,     4, 2, 1, 2)

        layout.addWidget(hp_group)

        # ── 출력 경로 ────────────────────────────
        out_group  = QGroupBox("출력")
        out_layout = QFormLayout(out_group)
        self._project_edit = QLineEdit("runs/train")
        self._name_edit    = QLineEdit("exp")
        out_layout.addRow("프로젝트:", self._project_edit)
        out_layout.addRow("실험 이름:", self._name_edit)
        layout.addWidget(out_group)

        layout.addStretch()

        # ── 실행 버튼 ────────────────────────────
        self._btn_start = QPushButton("▶  학습 시작")
        self._btn_start.setFixedHeight(40)
        self._btn_start.setStyleSheet(
            "background:#2a5298; color:white; font-weight:bold; border-radius:6px;"
        )
        self._btn_start.clicked.connect(self._start_training)

        self._btn_pause = QPushButton("⏸  일시정지")
        self._btn_pause.setFixedHeight(36)
        self._btn_pause.setEnabled(False)
        self._btn_pause.setCheckable(True)
        self._btn_pause.clicked.connect(self._toggle_pause)

        self._btn_stop = QPushButton("■  중단")
        self._btn_stop.setFixedHeight(36)
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_training)

        self._btn_export = QPushButton("📦  ONNX 내보내기")
        self._btn_export.setFixedHeight(36)
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(self._export_onnx)

        self._btn_copy = QPushButton("→  models/ 에 복사")
        self._btn_copy.setFixedHeight(36)
        self._btn_copy.setEnabled(False)
        self._btn_copy.clicked.connect(self._copy_to_models)

        layout.addWidget(self._btn_start)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self._btn_pause)
        btn_row.addWidget(self._btn_stop)
        layout.addLayout(btn_row)
        layout.addWidget(self._btn_export)
        layout.addWidget(self._btn_copy)

        return w

    # ── 오른쪽 패널 ──────────────────────────────
    def _build_right_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 샘플 이미지 그리드
        sample_group = QGroupBox("데이터셋 샘플 이미지")
        sample_vlay  = QVBoxLayout(sample_group)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(SampleGrid.THUMB * min(SampleGrid.MAX_CLASSES, 4) + 50)
        scroll.setStyleSheet("background:#0d1117; border:none;")
        self._sample_grid = SampleGrid()
        scroll.setWidget(self._sample_grid)
        sample_vlay.addWidget(scroll)

        layout.addWidget(sample_group)

        # 실시간 터미널
        term_group = QGroupBox("실시간 터미널")
        term_vlay  = QVBoxLayout(term_group)
        term_vlay.setSpacing(0)

        _mono = QFont("Courier New", 12)
        _hdr_style = (
            "background:#1a1f2e; color:#aaa9fc; border:none;"
            "padding:3px 6px; font-size:12px;"
        )

        # 고정 컬럼 헤더 (스크롤과 무관하게 항상 표시)
        self._col_header_lbl = QLabel("—")
        self._col_header_lbl.setFont(_mono)
        self._col_header_lbl.setStyleSheet(_hdr_style)
        self._col_header_lbl.setWordWrap(False)
        term_vlay.addWidget(self._col_header_lbl)

        self._terminal = QTextEdit()
        self._terminal.setReadOnly(True)
        self._terminal.setFont(QFont("Courier New", 13))
        self._terminal.setStyleSheet(
            "background:#0d1117; color:#c9d1d9; border:none;"
        )
        term_vlay.addWidget(self._terminal)

        btn_clear = QPushButton("지우기")
        btn_clear.setFixedHeight(26)
        btn_clear.clicked.connect(self._terminal.clear)
        term_vlay.addWidget(btn_clear)

        layout.addWidget(term_group, stretch=1)

        return w

    # ── 이벤트 핸들러 ────────────────────────────
    def _on_backend_changed(self, idx: int):
        is_mlx = idx == 1
        # MLX 백엔드는 모델/가중치 선택 불필요 (내장 CNN 사용)
        self._model_combo.setEnabled(not is_mlx)
        self._weights_edit.setEnabled(not is_mlx)
        # MLX 는 태스크가 classify 만 지원
        if is_mlx:
            self._task_combo.setCurrentIndex(0)
            self._task_combo.setEnabled(False)
        else:
            self._task_combo.setEnabled(True)

    def _on_device_changed(self, device: str):
        if device == "mps":
            self._workers_spin.setValue(0)
            self._amp_check.setChecked(False)
            self._cache_combo.setCurrentText("ram")
            self._batch_spin.setValue(-1)
            self._optimizer_combo.setCurrentText("AdamW")
        elif device in ("cuda", "0", "1"):
            import os
            self._workers_spin.setValue(min(8, os.cpu_count() or 4))
            self._amp_check.setChecked(True)

    def _on_task_changed(self, idx: int):
        task = "classify" if idx == 0 else "detect"
        self._model_combo.clear()
        if task == "classify":
            self._model_combo.addItems(_CLASSIFY_MODELS)
            self._imgsz_spin.setValue(224)
            self._ds_edit.setPlaceholderText("데이터셋 폴더 (train/val/클래스명/이미지)")
        else:
            self._model_combo.addItems(_DETECT_MODELS)
            self._imgsz_spin.setValue(640)
            self._ds_edit.setPlaceholderText("dataset.yaml 경로")

    def _browse_dataset(self):
        # yaml 또는 폴더 모두 허용
        path, _ = QFileDialog.getOpenFileName(
            self, "dataset.yaml 선택", str(PROJECT_ROOT), "YAML (*.yaml *.yml)"
        )
        if not path:
            # yaml 없으면 폴더 선택
            path = QFileDialog.getExistingDirectory(self, "데이터셋 폴더 선택")
        if path:
            self._ds_edit.setText(path)
            self._load_dataset_info(Path(path))

    def _load_dataset_info(self, path: Path):
        """데이터셋 폴더/yaml에서 클래스 목록 자동 로드 + 샘플 표시"""
        import re
        classes: list[str] = []

        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                text = path.read_text(encoding="utf-8")
                # names 파싱 (여러 형식 지원)
                try:
                    import yaml as _yaml
                    data = _yaml.safe_load(text)
                    names = data.get("names", [])
                    if isinstance(names, dict):
                        classes = [names[k] for k in sorted(names.keys())]
                    elif isinstance(names, list):
                        classes = [str(n) for n in names]
                except Exception:
                    pass
                if not classes:
                    m = re.search(r"names\s*:\s*\[([^\]]*)\]", text, re.DOTALL)
                    if m:
                        classes = [c.strip().strip("'\"")
                                   for c in m.group(1).split(",") if c.strip().strip("'\"")]
                # dataset root: source → path → yaml 부모
                root = None
                for key in ("source", "path"):
                    m2 = re.search(rf"^{key}\s*:\s*(.+)$", text, re.MULTILINE)
                    if m2:
                        p = Path(m2.group(1).strip())
                        if not p.is_absolute():
                            p = (path.parent / p).resolve()
                        if p.is_dir():
                            root = p
                            break
                self._dataset_root = root or path.parent
            except Exception:
                self._dataset_root = path.parent
        else:
            # 폴더에서 train/ 하위 폴더명 = 클래스
            self._dataset_root = path
            train_dir = path / "train"
            src = train_dir if train_dir.is_dir() else path
            classes = sorted(
                d.name for d in src.iterdir() if d.is_dir()
            )

        if classes:
            self._classes_label.setText("  /  ".join(classes))
        else:
            self._classes_label.setText("(감지 불가 — 폴더 구조 확인)")

        if self._dataset_root and self._dataset_root.is_dir():
            self._sample_grid.load_dataset(self._dataset_root)

    def _browse_weights(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "가중치 파일 선택", str(PROJECT_ROOT), "PyTorch (*.pt)"
        )
        if path:
            self._weights_edit.setText(path)

    # ── 학습 실행 ────────────────────────────────
    def _build_config(self) -> TrainConfig:
        task    = "classify" if self._task_combo.currentIndex() == 0 else "detect"
        weights = self._weights_edit.text().strip()
        model   = weights if weights else self._model_combo.currentText()
        classes = [c.strip() for c in self._classes_label.text().split("/") if c.strip()]

        ds_path = self._ds_edit.text().strip()
        # classify는 폴더를 받아야 함 — yaml이 입력됐으면 부모 폴더로 자동 변환
        if task == "classify":
            p = Path(ds_path)
            if p.suffix.lower() in (".yaml", ".yml"):
                ds_path = str(p.parent)

        return TrainConfig(
            dataset_yaml = ds_path,
            task         = task,
            model        = model,
            epochs       = self._epochs_spin.value(),
            batch        = self._batch_spin.value(),
            imgsz        = self._imgsz_spin.value(),
            device       = self._device_combo.currentText(),
            project      = self._project_edit.text().strip() or "runs/train",
            name         = self._name_edit.text().strip()    or "exp",
            patience     = self._patience_spin.value(),
            workers      = self._workers_spin.value(),
            cache        = self._cache_combo.currentText(),
            amp          = self._amp_check.isChecked(),
            optimizer    = self._optimizer_combo.currentText(),
            classes      = classes,
        )

    def _start_training(self):
        cfg = self._build_config()
        if not cfg.dataset_yaml:
            QMessageBox.warning(self, "경고", "데이터셋 경로를 지정해 주세요.")
            return

        self._terminal.clear()
        self._col_header_lbl.setText("—")
        self._progress.setValue(0)
        self._progress.setFormat("학습 중…  %p%")
        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(True)
        self._btn_pause.setChecked(False)
        self._btn_pause.setText("⏸  일시정지")
        self._btn_stop.setEnabled(True)
        self._btn_export.setEnabled(False)
        self._btn_copy.setEnabled(False)
        self._best_pt = ""

        use_mlx = self._backend_combo.currentIndex() == 1
        if use_mlx:
            if not mlx_available():
                QMessageBox.critical(self, "MLX 미설치",
                    "pip install mlx 을 실행한 뒤 재시도하세요.")
                self._btn_start.setEnabled(True)
                self._btn_pause.setEnabled(False)
                self._btn_stop.setEnabled(False)
                return
            self._worker = MlxTrainWorker(cfg)
        else:
            self._worker = TrainWorker(cfg)

        self._thread = QThread()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.line_out.connect(self._append_terminal)
        self._worker.col_header.connect(self._col_header_lbl.setText)
        self._worker.progress.connect(self._on_progress)
        self._worker.epoch_done.connect(self._on_epoch_done)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.finished.connect(self._on_thread_finished)

        self._thread.start()

    def _toggle_pause(self, checked: bool):
        if not self._worker:
            return
        if checked:
            self._worker.pause()
            self._btn_pause.setText("▶  재개")
            self._progress.setFormat("일시정지 중…")
            self._progress.setStyleSheet(
                self._progress.styleSheet().replace("#2a5298", "#7a5200")
            )
        else:
            self._worker.resume()
            self._btn_pause.setText("⏸  일시정지")
            self._progress.setFormat("학습 중…  %p%")
            self._progress.setStyleSheet(
                self._progress.styleSheet().replace("#7a5200", "#2a5298")
            )

    def _stop_training(self):
        if self._worker:
            self._worker.stop()

    def _export_onnx(self):
        if not self._best_pt:
            return
        try:
            onnx_path = export_to_onnx(self._best_pt, self._imgsz_spin.value())
            self._append_terminal(f"[ONNX] {onnx_path}")
            self._btn_copy.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "ONNX 변환 오류", str(e))

    def _copy_to_models(self):
        onnx_path = self._best_pt.replace(".pt", ".onnx")
        if not Path(onnx_path).exists():
            QMessageBox.warning(self, "경고", "ONNX 파일이 없습니다. 먼저 내보내기 하세요.")
            return
        dest_dir = PROJECT_ROOT / "models"
        dest_dir.mkdir(exist_ok=True)
        dest = dest_dir / Path(onnx_path).name
        shutil.copy2(onnx_path, dest)
        self._append_terminal(f"[복사 완료] {dest}")
        QMessageBox.information(self, "완료", f"models/ 에 복사되었습니다:\n{dest}")

    # ── 워커 시그널 수신 ─────────────────────────
    def _append_terminal(self, text: str):
        self._terminal.append(text)
        sb = self._terminal.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_progress(self, pct: int):
        self._progress.setValue(pct)
        done = self._epochs_spin.value() * pct // 100
        self._progress.setFormat(
            f"{done}/{self._epochs_spin.value()} 에포크  {pct}%"
        )

    def _on_epoch_done(self, epoch: int, box: float, cls: float):
        pass  # 필요 시 손실 차트 등 추가

    def _on_finished(self, best_pt: str):
        self._best_pt = best_pt
        self._progress.setValue(100)
        self._progress.setFormat("완료")
        # MLX 출력(.npz)은 ONNX 직접 변환 미지원
        is_npz = best_pt.endswith(".npz")
        self._btn_export.setEnabled(not is_npz)
        if is_npz:
            self._append_terminal(
                "[MLX] 학습 완료. best.npz 저장됨.\n"
                "      ONNX 변환: mlx.onnx 패키지 또는 CoreML 변환 필요 (추후 지원 예정)"
            )

    def _on_error(self, msg: str):
        self._append_terminal(f"\n[오류] {msg}")
        self._progress.setFormat("오류")

    def _on_thread_finished(self):
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_pause.setChecked(False)
        self._btn_pause.setText("⏸  일시정지")
        self._btn_stop.setEnabled(False)
        self._worker = None
        self._thread = None
