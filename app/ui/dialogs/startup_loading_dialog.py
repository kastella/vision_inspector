"""
app/ui/dialogs/startup_loading_dialog.py

프로그램 시작 시 현재 활성 차종의 어댑터를 로드하는 모달 다이얼로그.
"""
from __future__ import annotations
import logging

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QProgressBar, QPushButton,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

from app.core.adapter_registry import AdapterRegistry
from app.core.vehicle_type import VehicleType

logger = logging.getLogger(__name__)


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

        root = QVBoxLayout(self)
        root.setSpacing(16)
        root.setContentsMargins(32, 32, 32, 32)

        # 앱 이름
        lbl_title = QLabel("Vision Inspector")
        font = QFont()
        font.setPointSize(18)
        font.setBold(True)
        lbl_title.setFont(font)
        lbl_title.setAlignment(Qt.AlignCenter)
        root.addWidget(lbl_title)

        # 차종 이름
        self._lbl_vt = QLabel(f"차종: {self._active_vt.name}")
        self._lbl_vt.setAlignment(Qt.AlignCenter)
        root.addWidget(self._lbl_vt)

        # 상태 텍스트
        self._lbl_status = QLabel("모델 로딩 중…")
        self._lbl_status.setAlignment(Qt.AlignCenter)
        root.addWidget(self._lbl_status)

        # 진행바
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFixedHeight(22)
        root.addWidget(self._progress)

        # 하단 버튼 행 (건너뛰기)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._btn_skip = QPushButton("건너뛰기")
        self._btn_skip.setFixedWidth(100)
        self._btn_skip.clicked.connect(self._on_skip)
        btn_row.addWidget(self._btn_skip)
        root.addLayout(btn_row)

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
