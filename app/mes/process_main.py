"""
app/mes/process_main.py
MES 통신 창 독립 프로세스 진입점

실행 방법:
    python -m app.mes.process_main  (또는 subprocess로 호출)
"""
from __future__ import annotations
import os
import sys
import signal


def run(mes_config_dict: dict | None = None, watchdog: dict | None = None):
    """
    별도 프로세스에서 호출되는 진입점.
    mes_config_dict: multiprocessing으로 넘길 때 사용.
    """
    # 프로젝트 루트를 sys.path에 추가 (spawn 방식에서 필요)
    from pathlib import Path
    project_root = Path(__file__).resolve().parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt

    from app.core.config import AppConfig, MesConfig
    from app.core.config import setup_logger
    from app.mes.window import MesWindow

    setup_logger("mes", "INFO")

    app = QApplication(sys.argv)
    app.setApplicationName("MES 통신 모니터")

    if mes_config_dict:
        cfg = MesConfig(**{
            k: v for k, v in mes_config_dict.items()
            if k in MesConfig.__dataclass_fields__
        })
    else:
        cfg = AppConfig.load().mes

    # 백그라운드 실행 — 앱 종료 방지 위해 quitOnLastWindowClosed=False
    app.setQuitOnLastWindowClosed(False)
    window = MesWindow(cfg, watchdog=watchdog)
    # 창은 숨긴 상태로 시작 (IPC "SHOW_MES_WINDOW" 로 표시)
    window.hide()
    sys.exit(app.exec())


if __name__ == "__main__":
    run()
