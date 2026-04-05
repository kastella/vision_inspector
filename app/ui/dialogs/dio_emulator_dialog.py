"""
app/ui/dialogs/dio_emulator_dialog.py
DIO 접점 에뮬레이터 — 하드웨어 없이 채널 ON/OFF 시뮬레이션
실제 HW DIO 신호가 들어오면 버튼에도 자동 반영
"""
from __future__ import annotations
import logging

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QGroupBox,
)

logger = logging.getLogger(__name__)

_DIO_TOTAL = 32
_DIO_COLS  = 8

# 수동 에뮬레이션 상태 스타일
_STYLE_OFF = (
    "QPushButton{background:#2d2d2d; color:#888; border:1px solid #444;"
    " border-radius:4px; font-size:11px;}"
    "QPushButton:hover{border-color:#666;}"
)
_STYLE_ON = (
    "QPushButton{background:#0055cc; color:#ffffff; border:2px solid #3399ff;"
    " border-radius:4px; font-size:11px; font-weight:700;}"
    "QPushButton:hover{background:#0066ee;}"
)
# 실제 HW 신호로 ON된 버튼 (에뮬레이션 ON과 구별: 초록 계열)
_STYLE_HW_ON = (
    "QPushButton{background:#006622; color:#aaffcc; border:2px solid #00cc44;"
    " border-radius:4px; font-size:11px; font-weight:700;}"
)
# HW ON + 에뮬 ON 동시 (밝은 초록)
_STYLE_BOTH_ON = (
    "QPushButton{background:#00aa33; color:#ffffff; border:2px solid #00ff66;"
    " border-radius:4px; font-size:11px; font-weight:700;}"
)


def _pick_style(emul_on: bool, hw_on: bool) -> str:
    if emul_on and hw_on:   return _STYLE_BOTH_ON
    if hw_on:               return _STYLE_HW_ON
    if emul_on:             return _STYLE_ON
    return _STYLE_OFF


class DioEmulatorDialog(QDialog):
    """
    실행 중인 TriggerManager에 채널 상태를 직접 주입해 DIO 트리거를 에뮬레이션.

    - 32개 토글 버튼: OFF(회색) / 에뮬 ON(파란색) / HW ON(초록) / 동시(밝은 초록)
    - 실제 HW 신호가 들어오면 sync_hardware_states() 호출로 버튼 자동 갱신
    - trigger_page 참조를 직접 받아 Qt 신호 없이 즉시 갱신
    """

    def __init__(self, trigger_mgr, trigger_page=None, parent=None):
        super().__init__(parent)
        self._mgr          = trigger_mgr
        self._trigger_page = trigger_page
        self._emul_states: list[bool] = [False] * _DIO_TOTAL   # 수동 에뮬 상태
        self._hw_states:   list[bool] = [False] * _DIO_TOTAL   # 실제 HW 상태
        self._btns: list[QPushButton] = []
        self._trigger_items = [
            t for t in trigger_mgr._triggers
            if t.enabled and t.type == "dio"
        ]

        self.setWindowTitle("DIO 접점 에뮬레이터")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.setMinimumWidth(500)
        self._build_ui()

        # ON 버튼이 있는 동안 100ms마다 상태 유지 (trigger page + trigger manager)
        self._hold_timer = QTimer(self)
        self._hold_timer.setInterval(100)
        self._hold_timer.timeout.connect(self._hold_tick)
        self._hold_timer.start()

    # ── UI ────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        info = QLabel(
            "버튼 클릭: 에뮬레이션 ON/OFF (파란색)\n"
            "실제 HW 신호가 들어오면 초록색으로 자동 반영됩니다."
        )
        info.setStyleSheet("color:#aaa; font-size:12px;")
        lay.addWidget(info)

        # 범례
        legend = QHBoxLayout()
        def _leg(color, text):
            l = QLabel(f"■ {text}")
            l.setStyleSheet(f"color:{color}; font-size:11px;")
            return l
        legend.addWidget(_leg("#3399ff", "에뮬레이션 ON"))
        legend.addWidget(_leg("#00cc44", "HW 실제 ON"))
        legend.addWidget(_leg("#00ff66", "에뮬+HW 동시 ON"))
        legend.addStretch()
        lay.addLayout(legend)

        # HW 동기화 상태 표시
        self._lbl_hw = QLabel("HW 신호 없음")
        self._lbl_hw.setStyleSheet("font-size:11px; color:#666;")
        lay.addWidget(self._lbl_hw)

        # 트리거 선택
        if self._trigger_items:
            trg_row = QHBoxLayout()
            trg_row.addWidget(QLabel("트리거:"))
            self._cmb = QComboBox()
            for t in self._trigger_items:
                self._cmb.addItem(t.name or t.id, t.id)
            self._cmb.currentIndexChanged.connect(self._on_trigger_changed)
            trg_row.addWidget(self._cmb, stretch=1)
            lay.addLayout(trg_row)
        else:
            warn = QLabel("⚠  활성화된 DIO 트리거가 없습니다. 트리거 설정을 확인하세요.")
            warn.setStyleSheet("color:#ffaa44;")
            lay.addWidget(warn)
            self._cmb = None

        # 접점 그리드
        grp = QGroupBox("접점 (클릭: 에뮬레이션 ON/OFF)")
        grid = QGridLayout(grp)
        grid.setSpacing(4)
        grid.setContentsMargins(8, 8, 8, 8)

        for idx in range(_DIO_TOTAL):
            row = idx // _DIO_COLS
            col = idx % _DIO_COLS
            btn = QPushButton(str(idx + 1))
            btn.setFixedSize(48, 44)
            btn.setStyleSheet(_STYLE_OFF)
            btn.clicked.connect(lambda _, i=idx: self._toggle(i))
            self._btns.append(btn)
            grid.addWidget(btn, row, col)

        lay.addWidget(grp)

        # 상태 요약
        self._lbl_summary = QLabel("모든 접점 OFF")
        self._lbl_summary.setStyleSheet("font-size:11px; color:#aaa;")
        self._lbl_summary.setWordWrap(True)
        lay.addWidget(self._lbl_summary)

        # 하단 버튼
        btn_row = QHBoxLayout()
        btn_all_on    = QPushButton("에뮬 전체 ON")
        btn_all_off   = QPushButton("에뮬 전체 OFF")
        btn_force     = QPushButton("⚡ 강제 트리거")
        btn_force.setToolTip(
            "접점 설정과 무관하게 즉시 트리거를 발사합니다.\n"
            "트리거 채널 미설정 시 테스트용으로 사용하세요."
        )
        btn_force.setStyleSheet(
            "QPushButton{background:#4a1a00; color:#ffaa44; border:1px solid #aa5500;"
            " border-radius:4px; font-weight:600;}"
            "QPushButton:hover{background:#661f00;}"
        )
        btn_close = QPushButton("닫기")
        btn_all_on.clicked.connect(self._all_on)
        btn_all_off.clicked.connect(self._all_off)
        btn_force.clicked.connect(self._force_trigger)
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_all_on)
        btn_row.addWidget(btn_all_off)
        btn_row.addWidget(btn_force)
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

    # ── 트리거 변경 ───────────────────────────
    def _on_trigger_changed(self):
        self._emul_states = [False] * _DIO_TOTAL
        self._hw_states   = [False] * _DIO_TOTAL
        self._refresh_all_btns()
        self._push_to_page()

    # ── 수동 토글 ─────────────────────────────
    def _toggle(self, idx: int):
        self._emul_states[idx] = not self._emul_states[idx]
        self._refresh_btn(idx)
        self._update_summary()
        self._push_to_page()
        self._check_trigger()

    def _all_on(self):
        self._emul_states = [True] * _DIO_TOTAL
        self._refresh_all_btns()
        self._update_summary()
        self._push_to_page()
        self._check_trigger()

    def _all_off(self):
        self._emul_states = [False] * _DIO_TOTAL
        self._refresh_all_btns()
        self._update_summary()
        self._push_to_page()

    # ── HW 실시간 상태 동기화 (외부에서 호출) ─
    def sync_hardware_states(self, trigger_id: str, states: dict):
        """MainWindow._on_dio_state_changed 에서 직접 호출 — HW 신호 반영."""
        if self._cmb is None:
            return
        if self._cmb.currentData() != trigger_id:
            return
        self._hw_states = [bool(states.get(i, False)) for i in range(_DIO_TOTAL)]
        self._refresh_all_btns()
        on_list = [str(i + 1) for i, v in enumerate(self._hw_states) if v]
        self._lbl_hw.setText(
            f"HW ON: {', '.join(on_list)}번" if on_list else "HW 신호 없음"
        )
        self._lbl_hw.setStyleSheet(
            "font-size:11px; color:#00cc44;" if on_list else "font-size:11px; color:#666;"
        )

    # ── 버튼 스타일 갱신 ─────────────────────
    def _refresh_btn(self, idx: int):
        e = self._emul_states[idx]
        h = self._hw_states[idx]
        self._btns[idx].setStyleSheet(_pick_style(e, h))
        state_str = []
        if e: state_str.append("에뮬 ON")
        if h: state_str.append("HW ON")
        tip = f"접점 {idx + 1}번"
        if state_str:
            tip += f" — {' / '.join(state_str)}"
        self._btns[idx].setToolTip(tip)

    def _refresh_all_btns(self):
        for i in range(_DIO_TOTAL):
            self._refresh_btn(i)

    def _update_summary(self):
        on_list = [str(i + 1) for i, v in enumerate(self._emul_states) if v]
        self._lbl_summary.setText(
            f"에뮬 ON: {', '.join(on_list)}번" if on_list else "에뮬레이션 접점 없음"
        )

    # ── 지속 신호 유지 (100ms 주기) ──────────
    def _hold_tick(self):
        """ON 상태인 채널이 있는 동안 trigger page 상태를 주기적으로 갱신."""
        if any(self._emul_states) or any(self._hw_states):
            self._push_to_page()

    def closeEvent(self, event):
        self._hold_timer.stop()
        super().closeEvent(event)

    # ── TriggerPage 직접 갱신 ────────────────
    def _push_to_page(self):
        if self._trigger_page is None or self._cmb is None:
            return
        trigger_id = self._cmb.currentData()
        if not trigger_id:
            return
        # 에뮬 + HW 상태 합산하여 트리거 페이지에 전달
        combined = {i: bool(self._emul_states[i] or self._hw_states[i])
                    for i in range(_DIO_TOTAL)}
        self._trigger_page.update_live_states(trigger_id, combined)

    # ── 강제 트리거 (접점 설정 무시) ─────────
    def _force_trigger(self):
        """dio_trigger_channels 설정과 무관하게 즉시 TriggerEvent를 큐에 삽입."""
        from app.core.trigger_manager import TriggerEvent

        if self._cmb is None:
            # DIO 트리거 없음 → 소프트웨어 트리거로 대체
            logger.warning(
                "강제 트리거: 활성 DIO 트리거 없음 — 소프트웨어 트리거로 대체"
            )
            self._mgr._queue.put(TriggerEvent("force", "software", []))
            return

        trigger_id = self._cmb.currentData()
        trigger = next((t for t in self._mgr._triggers if t.id == trigger_id), None)
        if trigger is None:
            logger.error(
                f"강제 트리거: trigger_id '{trigger_id}' 를 TriggerManager에서 찾지 못함"
                f" (등록된 트리거: {[t.id for t in self._mgr._triggers]})"
            )
            return

        logger.info(
            f"강제 트리거 발생: [{trigger.name}]  "
            f"카메라={list(trigger.camera_indices) or '전체'}"
        )
        self._mgr._queue.put(
            TriggerEvent(trigger_id, "dio", list(trigger.camera_indices))
        )

    # ── TriggerManager 트리거 조건 판정 ──────
    def _check_trigger(self):
        if self._cmb is None:
            return
        trigger_id = self._cmb.currentData()
        if not trigger_id:
            return
        combined = {i: bool(self._emul_states[i] or self._hw_states[i])
                    for i in range(_DIO_TOTAL)}
        on_chs = [i for i, v in combined.items() if v]
        logger.debug(
            f"에뮬 채널 갱신 [{trigger_id}]: ON={on_chs or '없음'}"
        )
        self._mgr.emulate_channels(trigger_id, combined)
