"""
app/training/trainer.py
YOLO 학습 백엔드 — ultralytics CLI subprocess 실행

subprocess로 실행하여 터미널 출력을 실시간으로 Qt 시그널로 전달.
ultralytics 미설치 시 설치 유도 메시지 표시.
"""
from __future__ import annotations
import logging
import subprocess
import sys
import re
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa
        return True
    except ImportError:
        return False


@dataclass
class TrainConfig:
    dataset_yaml:  str  = ""
    task:          str  = "classify"   # classify | detect
    model:         str  = "yolov8n-cls"  # 아키텍처명 또는 .pt 경로
    epochs:        int  = 100
    batch:         int  = 16
    imgsz:         int  = 224          # classify 기본 224, detect 640
    device:        str  = "auto"       # auto | cpu | mps | cuda | 0
    project:       str  = "runs/train"
    name:          str  = "exp"
    patience:      int  = 50
    workers:       int  = 4
    cache:         str  = "ram"    # "ram" | "disk" | ""
    amp:           bool = False    # Automatic Mixed Precision (MPS에서는 False 권장)
    optimizer:     str  = "AdamW"  # AdamW | Adam | SGD | auto
    roi:           list = field(default_factory=list)
    classes:       list = field(default_factory=list)


class TrainWorker(QObject):
    """
    ultralytics CLI를 subprocess로 실행하고
    stdout/stderr를 실시간 시그널로 전달.
    """
    line_out    = Signal(str)            # 터미널 출력 한 줄
    col_header  = Signal(str)            # 고정 컬럼 헤더 텍스트
    progress    = Signal(int)            # 0~100 (에포크 기준)
    epoch_done  = Signal(int, float, float)  # epoch, box_loss, cls_loss
    finished    = Signal(str)            # 완료된 best.pt 경로
    error       = Signal(str)

    def __init__(self, cfg: TrainConfig, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._proc: subprocess.Popen | None = None
        self._save_dir: str = ""   # 출력에서 파싱한 실제 저장 경로

    # ──────────────────────────────────────────
    # 실행
    # ──────────────────────────────────────────
    def run(self):
        if not ultralytics_available():
            self.error.emit(
                "ultralytics 가 설치되어 있지 않습니다.\n"
                "아래 명령어로 설치하세요:\n\n"
                "  pip install ultralytics"
            )
            return

        cfg = self.cfg
        device = _resolve_device(cfg.device)
        model_arg = cfg.model if cfg.model.endswith(".pt") else f"{cfg.model}.pt"

        yolo_exe = _find_yolo()
        if not yolo_exe:
            self.error.emit(
                "yolo 실행 파일을 찾을 수 없습니다.\n"
                "pip install ultralytics 후 재시도하세요."
            )
            return

        cmd = [
            yolo_exe,
            cfg.task, "train",
            f"model={model_arg}",
            f"data={cfg.dataset_yaml}",
            f"epochs={cfg.epochs}",
            f"batch={cfg.batch}",
            f"imgsz={cfg.imgsz}",
            f"device={device}",
            f"project={cfg.project}",
            f"name={cfg.name}",
            f"patience={cfg.patience}",
            f"workers={cfg.workers}",
            f"amp={str(cfg.amp).lower()}",
            f"optimizer={cfg.optimizer}",
        ]
        if cfg.cache and cfg.cache != "없음":
            cmd.append(f"cache={cfg.cache}")

        self.line_out.emit("$ " + " ".join(cmd))
        self.line_out.emit("")

        # ── 컬럼 헤더 (터미널 상단 고정 표시) ──
        SEP = "─" * 76
        if cfg.task == "classify":
            col_header = "\n".join([
                SEP,
                f"  {'에포크':<12}{'GPU 메모리':<13}{'손실(loss)':<14}"
                f"{'인스턴스':<12}{'이미지 크기':<12}",
                SEP,
            ])
        else:
            col_header = "\n".join([
                SEP,
                f"  {'에포크':<12}{'GPU 메모리':<13}{'박스 손실':<12}"
                f"{'클래스 손실':<13}{'DFL 손실':<12}{'인스턴스':<10}{'이미지 크기':<12}",
                SEP,
            ])
        self.col_header.emit(col_header)

        import os
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"   # 서브프로세스 출력 즉시 플러시

        try:
            kwargs = dict(
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            if sys.platform != "win32":
                kwargs["start_new_session"] = True   # 새 프로세스 그룹 → killpg 가능
            self._proc = subprocess.Popen(cmd, **kwargs)

            for raw_line in self._proc.stdout:
                for line in re.split(r"\r(?!\n)", raw_line):
                    line = line.rstrip()
                    if not line:
                        continue
                    self.line_out.emit(line)
                    self._parse_progress(line, cfg.epochs)
                    self._parse_save_dir(line)

            self._proc.wait()
            rc = self._proc.returncode

            if rc == 0:
                best_pt = self._resolve_best_pt(cfg)
                self.line_out.emit(f"\n{'─'*60}\n[완료] best.pt → {best_pt}")
                self.finished.emit(best_pt)
            else:
                self.error.emit(f"학습 프로세스 종료 코드: {rc}")

        except Exception as e:
            logger.error(f"학습 실행 오류: {e}")
            self.line_out.emit(f"[오류] {e}")
            self.error.emit(str(e))

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._resume_proc()   # SIGSTOP 상태라면 먼저 해제해야 terminate가 전달됨
            self._proc.terminate()
            self.line_out.emit("\n[중단] 학습이 중단되었습니다.")

    def pause(self):
        """프로세스 그룹 전체 일시정지 (크로스 플랫폼)"""
        if not (self._proc and self._proc.poll() is None):
            return
        try:
            if sys.platform == "win32":
                _win_suspend_tree(self._proc.pid, suspend=True)
            else:
                import signal, os
                os.killpg(os.getpgid(self._proc.pid), signal.SIGSTOP)
            self.line_out.emit("\n[일시정지] 학습이 일시정지되었습니다.")
        except Exception as e:
            self.line_out.emit(f"[경고] 일시정지 실패: {e}")

    def resume(self):
        """프로세스 그룹 전체 재개 (크로스 플랫폼)"""
        self._resume_proc()
        self.line_out.emit("\n[재개] 학습을 재개합니다.")

    def _resume_proc(self):
        if not (self._proc and self._proc.poll() is None):
            return
        try:
            if sys.platform == "win32":
                _win_suspend_tree(self._proc.pid, suspend=False)
            else:
                import signal, os
                os.killpg(os.getpgid(self._proc.pid), signal.SIGCONT)
        except Exception:
            pass

    # ──────────────────────────────────────────
    # save_dir 파싱 (ultralytics 출력에서 실제 저장 경로 추출)
    # ──────────────────────────────────────────
    def _parse_save_dir(self, line: str):
        # 예: "save_dir=/Users/ms_c/runs/classify/runs/train/exp"
        m = re.search(r"save_dir=([^\s,]+)", line)
        if m:
            self._save_dir = m.group(1).strip()

    def _resolve_best_pt(self, cfg: TrainConfig) -> str:
        """실제 best.pt 경로 결정 — save_dir 파싱 우선, 없으면 glob 탐색"""
        # 1) 출력에서 파싱한 save_dir 사용
        if self._save_dir:
            p = Path(self._save_dir) / "weights" / "best.pt"
            if p.exists():
                return str(p)

        # 2) glob으로 프로젝트 디렉터리 전체 탐색 (가장 최근 best.pt)
        import glob as _glob
        import os
        patterns = [
            str(Path(cfg.project) / "**" / "best.pt"),
            str(Path(cfg.project).parent / "**" / "best.pt"),
        ]
        candidates = []
        for pat in patterns:
            candidates.extend(_glob.glob(pat, recursive=True))
        if candidates:
            return max(candidates, key=os.path.getmtime)

        # 3) fallback — 예측 경로
        return str(Path(cfg.project) / cfg.name / "weights" / "best.pt")

    # ──────────────────────────────────────────
    # 진행상황 파싱
    # ──────────────────────────────────────────
    def _parse_progress(self, line: str, total_epochs: int):
        # ultralytics 출력 예: "      1/100      1.23G    0.4521    0.3212  ..."
        m = re.search(r"^\s*(\d+)/(\d+)\b", line)
        if m:
            ep    = int(m.group(1))
            total = int(m.group(2))
            pct   = int(ep / total * 100)
            self.progress.emit(pct)

            # loss 값 파싱 (공백 구분 숫자 컬럼)
            nums = re.findall(r"(\d+\.\d+)", line)
            box = float(nums[1]) if len(nums) > 1 else 0.0
            cls = float(nums[2]) if len(nums) > 2 else 0.0
            self.epoch_done.emit(ep, box, cls)


# ──────────────────────────────────────────────
# ONNX 내보내기
# ──────────────────────────────────────────────
def export_to_onnx(pt_path: str, imgsz: int = 640) -> str:
    """best.pt → best.onnx 변환, ONNX 경로 반환"""
    if not ultralytics_available():
        raise RuntimeError("ultralytics 미설치")
    from ultralytics import YOLO
    model = YOLO(pt_path)
    model.export(format="onnx", imgsz=imgsz, simplify=True)
    onnx_path = pt_path.replace(".pt", ".onnx")
    logger.info(f"ONNX 내보내기 완료: {onnx_path}")
    return onnx_path


def _find_yolo() -> str | None:
    """ultralytics yolo CLI 실행 파일 경로 반환"""
    import shutil
    # 1) PATH에서 찾기
    found = shutil.which("yolo")
    if found:
        return found
    # 2) 현재 Python 인터프리터 옆 bin 디렉터리
    bin_dir = Path(sys.executable).parent
    for name in ("yolo", "yolo.exe"):
        p = bin_dir / name
        if p.exists():
            return str(p)
    return None


def _win_suspend_tree(pid: int, suspend: bool):
    """
    Windows 전용 — 프로세스 트리 전체 일시정지/재개.
    psutil이 있으면 사용, 없으면 NtSuspendProcess/NtResumeProcess (ntdll) 직접 호출.
    """
    try:
        import psutil
        procs = [psutil.Process(pid)] + psutil.Process(pid).children(recursive=True)
        for p in procs:
            try:
                p.suspend() if suspend else p.resume()
            except Exception:
                pass
        return
    except ImportError:
        pass

    # psutil 없는 경우 — ntdll 직접 호출
    import ctypes, ctypes.wintypes
    ntdll = ctypes.WinDLL("ntdll")
    PROCESS_SUSPEND_RESUME = 0x0800
    kernel32 = ctypes.WinDLL("kernel32")

    def _act(target_pid: int):
        h = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, target_pid)
        if not h:
            return
        try:
            if suspend:
                ntdll.NtSuspendProcess(h)
            else:
                ntdll.NtResumeProcess(h)
        finally:
            kernel32.CloseHandle(h)

    # 자식 프로세스도 포함
    import subprocess as _sp
    try:
        out = _sp.check_output(
            ["wmic", "process", "where",
             f"ParentProcessId={pid}", "get", "ProcessId"],
            text=True, stderr=_sp.DEVNULL,
        )
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                _act(int(line))
    except Exception:
        pass
    _act(pid)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
