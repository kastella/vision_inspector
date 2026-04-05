"""
Vision Inspector — 메인 진입점
"""
import os
import sys
import signal
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from app.ui.main_window import MainWindow
from app.core.config import AppConfig
from app.core.config import setup_logger

logger = setup_logger(__name__)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C 종료 허용

    app = QApplication(sys.argv)
    app.setApplicationName("Vision Inspector")
    app.setApplicationVersion("1.0.0")
    app.setAttribute(Qt.AA_UseHighDpiPixmaps)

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

    window = MainWindow(config)
    window.show()

    logger.info("Vision Inspector 시작")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
