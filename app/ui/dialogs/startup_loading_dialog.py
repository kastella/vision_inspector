"""
app/ui/dialogs/startup_loading_dialog.py

프로그램 시작 시 현재 활성 차종의 어댑터를 로드하는 모달 다이얼로그.
"""
from __future__ import annotations
import logging
from pathlib import Path

from PySide6.QtWidgets import QDialog
from PySide6.QtCore import Qt, QTimer

from app.core.adapter_registry import AdapterRegistry
from app.core.vehicle_type import VehicleType
from app.ui._ui_loader import load_ui

logger = logging.getLogger(__name__)

_UI_PATH = Path(__file__).parent / "startup_loading_dialog.ui"


class StartupLoadingDialog(QDialog):
    """
    활성 차종의 어댑터를 백그라운드 로드하는 시작 다이얼로그.

    사용 예:
        dlg = StartupLoadingDialog(active_vt)
        dlg.exec()   # 로드 완료될 때까지 블로킹
    """

    def __init__(self, active_vt: VehicleType, parent=None):
        super().__init__(parent)
        self._active_vt = active_vt
        self._finished = False

        self._build_ui()
        self._start_loading()

    # ── UI 구성 ─────────────────────────────────
    def _build_ui(self):
        self.setWindowTitle("Vision Inspector — 시작")
        self.setWindowFlags(
            Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint
        )
        self.setFixedWidth(480)
        self.setModal(True)

        load_ui(self, _UI_PATH)
        self._lbl_vt.setText(f"차종: {self._active_vt.name}")
        self._btn_skip.clicked.connect(self._on_skip)

    # ── 로딩 시작 ────────────────────────────────
    def _start_loading(self):
        reg = AdapterRegistry.instance()

        # 이미 해당 차종이 로드되어 있으면 즉시 완료
        if reg.is_loaded(self._active_vt.id):
            logger.info("어댑터 이미 로드됨 — 시작 다이얼로그 스킵")
            QTimer.singleShot(0, self.accept)
            return

        reg.load_progress.connect(self._on_progress)
        reg.load_complete.connect(self._on_complete)
        reg.load_all_async([self._active_vt])

    # ── 시그널 핸들러 ─────────────────────────────
    def _on_progress(self, current: int, total: int, message: str):
        pct = int(current / max(total, 1) * 100)
        self._progress.setValue(pct)
        # 너무 긴 메시지 자르기
        short = message if len(message) <= 50 else message[:47] + "…"
        self._lbl_status.setText(f"({current}/{total})  {short}")

    def _on_complete(self):
        if self._finished:
            return
        self._finished = True
        self._progress.setValue(100)
        self._lbl_status.setText("로딩 완료")
        # 짧게 보여준 뒤 닫기
        QTimer.singleShot(400, self.accept)

    def _on_skip(self):
        """로딩 도중 건너뛰면 백그라운드 로드는 계속 진행된다."""
        self._finished = True
        self.accept()

    # ── 닫기 방지 (X 버튼 없음, Esc 무시) ──────────
    def reject(self):
        # Esc 키로 닫기 방지 (사용자가 건너뛰기 버튼만 쓰도록)
        pass
