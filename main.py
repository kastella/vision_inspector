"""
Vision Inspector — 메인 진입점
"""
import os
import sys
import signal
import importlib.util

if sys.platform == "darwin":
    import unicodedata
    sys.path = [unicodedata.normalize("NFD", p) if isinstance(p, str) else p
                for p in sys.path]

# PaddlePaddle C++ glog / ONNX Runtime verbose 출력 억제 (가능한 한 이른 시점에 설정)
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("FLAGS_call_stack_level", "0")
os.environ.setdefault("PADDLE_DISTRIB_LOG_LEVEL", "3")
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

# ── 의존성 사전 체크 ────────────────────────────────────────────────────────
# (패키지명, import명, 설치 명령)
_REQUIRED = [
    ("PySide6",       "PySide6",       "pip install PySide6>=6.6.0"),
    ("opencv-python", "cv2",           "pip install opencv-python>=4.9.0"),
    ("numpy",         "numpy",         "pip install numpy>=1.26.0"),
    ("Pillow",        "PIL",           "pip install Pillow>=10.0.0"),
    ("onnxruntime",   "onnxruntime",   "pip install onnxruntime>=1.17.0"),
    ("paddlepaddle",  "paddle",        "pip install paddlepaddle>=2.6.0"),
    ("paddleocr",     "paddleocr",     "pip install paddleocr>=2.7.0"),
    ("SQLAlchemy",    "sqlalchemy",    "pip install SQLAlchemy>=2.0.0"),
    ("tomli-w",       "tomli_w",       "pip install tomli-w>=1.0.0"),
    ("pyzmq",         "zmq",           "pip install pyzmq>=25.0.0"),
    ("scipy",         "scipy",         "pip install scipy>=1.12.0"),
    ("pandas",        "pandas",        "pip install pandas>=2.0.0"),
    ("openpyxl",      "openpyxl",      "pip install openpyxl>=3.1.0"),
]

def _check_dependencies() -> None:
    missing = []
    for pkg_name, import_name, install_cmd in _REQUIRED:
        if importlib.util.find_spec(import_name) is None:
            missing.append((pkg_name, install_cmd))

    if not missing:
        return

    lines = ["=" * 60,
             "Vision Inspector 실행 불가 — 누락된 패키지:",
             ""]
    for pkg_name, install_cmd in missing:
        lines.append(f"  ✗ {pkg_name}")
        lines.append(f"      설치: {install_cmd}")
    lines += ["",
              "또는 한 번에 설치:",
              "  pip install -r requirements.txt",
              "=" * 60]
    sys.exit("\n".join(lines))

_check_dependencies()
# ───────────────────────────────────────────────────────────────────────────

from PySide6.QtWidgets import QApplication
from app.ui.main_window import MainWindow
from app.core.config import AppConfig
from app.core.config import setup_logger

logger = setup_logger(__name__)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C 종료 허용

    app = QApplication(sys.argv)
    app.setApplicationName("Vision Inspector")
    app.setApplicationVersion("1.0.0")

    config = AppConfig.load()

    # 활성 차종의 어댑터를 미리 로드 (시작 진행 다이얼로그)
    from app.core.vehicle_type import VehicleTypeRepository
    from app.ui.dialogs.startup_loading_dialog import StartupLoadingDialog

    vt_repo = VehicleTypeRepository()
    vts = vt_repo.all
    if vts:
        candidate = vt_repo.get(config.active_recipe)
        active_vt = candidate if candidate else vts[0]
        dlg = StartupLoadingDialog(active_vt)
        dlg.exec()

    # MES 통신 프로세스 (enabled=True 일 때만)
    mes_launcher = None
    if config.mes.enabled:
        from app.mes.launcher import MesLauncher
        mes_launcher = MesLauncher(config.mes)
        mes_launcher.start()

    window = MainWindow(config, mes_launcher=mes_launcher)

    # MES IPC 수신 → 메인 윈도우로 라우팅
    if mes_launcher:
        mes_launcher.on_message = window.on_mes_message

    window.show()

    logger.info("Vision Inspector 시작")
    ret = app.exec()

    if mes_launcher:
        mes_launcher.stop()

    sys.exit(ret)


if __name__ == "__main__":
    main()
