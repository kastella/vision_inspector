"""
app/ui/dialogs/auto_test_dialog.py
자동검사 테스트 팝업 — 더미 데이터로 전체 시퀀스를 단계별/원클릭 실행.

시퀀스:
  1) 트리거 발생
  2) 사양값 검색 (커밋/차번)
  3) 검사 진행 (inspect_once)
  4) 결과 표출 (메인 UI 반영)
  5) 결과 전송 (VS03 + VS15)
  6) 트리거 대기 복귀
"""
from __future__ import annotations
import csv
import logging
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QLabel, QComboBox, QSpinBox

from app.ui._ui_loader import load_ui

_UI_PATH = Path(__file__).parent / "auto_test_dialog.ui"
_CSV_PATH = Path(__file__).parents[3] / "data" / "dummy_sequence.csv"

_VS08_COLUMNS = [
    "body_number", "commit", "options",
    "int_color", "ext_color", "p_codes[i]", "q_codes[i]",
]

# 색상 코드 → 콤보박스 표시값
_COLOR_MAP: dict[str, str] = {
    "WHT": "WHITE",  "WHITE": "WHITE",
    "BLK": "BLACK",  "BLACK": "BLACK",
    "GRY": "SILVER", "SLV": "SILVER", "SILVER": "SILVER",
    "RED": "RED",
}

logger = logging.getLogger(__name__)


class AutoTestDialog(QDialog):
    """자동검사 시퀀스 단계별 테스트 다이얼로그 (비모달)."""

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self._mw = main_window
        self.setWindowTitle("🧪 자동검사 테스트")
        self.setModal(False)
        self.setMinimumSize(520, 520)

        load_ui(self, _UI_PATH)

        # ── 서열 CSV 로드 ─────────────────────────────────────────────
        self._sequences: list[dict] = []
        self._load_sequences()
        self.cb_sequence.currentIndexChanged.connect(self._on_sequence_changed)

        # ── 카메라별 참조 컬럼 매핑 (동적 행 추가) ──────────────────
        self._cam_rows: list[tuple[int, QComboBox, QSpinBox]] = []
        mg = self.gb_map.layout()
        cams = []
        try:
            cams = [(i, c) for i, c in enumerate(main_window.recipe.cameras)
                    if getattr(c, "enabled", True)]
        except Exception:
            pass
        if not cams:
            mg.addWidget(QLabel("(레시피에 활성 카메라 없음)"), 1, 0, 1, 3)
        for r, (idx, cam) in enumerate(cams, start=1):
            label = getattr(cam, "label", f"CAM{idx}") or f"CAM{idx}"
            mg.addWidget(QLabel(f"[{idx}] {label}"), r, 0)
            cb = QComboBox(); cb.addItems(_VS08_COLUMNS)
            sp = QSpinBox(); sp.setRange(0, 999); sp.setEnabled(False)
            def _toggle(text: str, sp=sp):
                sp.setEnabled(text.startswith("p_codes") or text.startswith("q_codes"))
            cb.currentTextChanged.connect(_toggle)
            mg.addWidget(cb, r, 1)
            mg.addWidget(sp, r, 2)
            self._cam_rows.append((idx, cb, sp))

        # 시그널
        self.btn_step1.clicked.connect(self._step1_trigger)
        self.btn_step2.clicked.connect(self._step2_lookup)
        self.btn_step3.clicked.connect(self._step3_inject)
        self.btn_step4.clicked.connect(self._step4_inspect)
        self.btn_step5.clicked.connect(self._step5_send)
        self.btn_step6.clicked.connect(self._step6_wait)
        self.btn_scenario.clicked.connect(self._run_scenario)
        self.btn_clear_log.clicked.connect(self.log.clear)

    # ── CSV 서열 로드 ────────────────────────────────────────────────
    def _load_sequences(self) -> None:
        self._sequences.clear()
        self.cb_sequence.blockSignals(True)
        self.cb_sequence.clear()
        if not _CSV_PATH.exists():
            self.cb_sequence.addItem(f"(CSV 없음: {_CSV_PATH.name})")
            self.cb_sequence.blockSignals(False)
            return
        try:
            with open(_CSV_PATH, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self._sequences.append(dict(row))
            for row in self._sequences:
                self.cb_sequence.addItem(
                    f"{row.get('body_number', '?')}  /  커밋 {row.get('commit', '?')}"
                )
        except Exception as e:
            self.cb_sequence.addItem(f"(CSV 읽기 실패: {e})")
        self.cb_sequence.blockSignals(False)
        if self._sequences:
            self._on_sequence_changed(0)

    def _on_sequence_changed(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._sequences):
            return
        row = self._sequences[idx]
        self.ed_body.setText(row.get("body_number", "").strip())
        self.ed_commit.setText(row.get("commit", "").strip())
        self.ed_options.setText(row.get("options", "").strip())
        int_color = _COLOR_MAP.get(row.get("int_color", "").strip().upper(), "")
        ext_color = _COLOR_MAP.get(row.get("ext_color", "").strip().upper(), "")
        if int_color:
            self.cb_int_color.setCurrentText(int_color)
        if ext_color:
            self.cb_ext_color.setCurrentText(ext_color)
        self.te_p_codes.setPlainText(row.get("p_codes", "").strip().replace("|", "\n"))
        self.te_q_codes.setPlainText(row.get("q_codes", "").strip().replace("|", "\n"))

    # ── 유틸 ────────────────────────────────────────────────────────
    def _append(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.log.appendPlainText(f"[{ts}] {msg}")

    # ── 각 단계 ────────────────────────────────────────────────────
    def _step1_trigger(self):
        mw = self._mw
        self._append("① 트리거 발생")
        if mw._thread and mw._thread.isRunning():
            mw._thread.software_trigger()
            self._append("  → SW 트리거 큐에 삽입됨")
        else:
            self._append("  → 검사 스레드 미실행 (④에서 직접 inspect_once 실행)")

    def _step2_lookup(self):
        mw = self._mw
        body = self.ed_body.text().strip()
        commit = self.ed_commit.text().strip()
        self._append(f"② 사양값 검색 body={body} commit={commit}")
        if mw.mes_launcher:
            try:
                mw.mes_launcher.lookup_sequence(body_number=body, commit=commit)
                self._append("  → SEQ_LOOKUP 요청 송신 (응답은 on_mes_message에서 수신)")
            except Exception as e:
                self._append(f"  ⚠ 실패: {e}")
        else:
            self._append("  ⚠ mes_launcher 없음 — 시뮬레이션만 진행")

    def _step3_inject(self):
        """MES 응답을 기다리지 않고 더미 VS08을 직접 주입."""
        mw = self._mw
        p_codes = [s.strip() for s in self.te_p_codes.toPlainText().splitlines() if s.strip()]
        q_codes = [s.strip() for s in self.te_q_codes.toPlainText().splitlines() if s.strip()]
        row = {
            "body_number": self.ed_body.text().strip(),
            "commit":      self.ed_commit.text().strip(),
            "options":     self.ed_options.text().strip(),
            "ext_color":   self.cb_ext_color.currentText(),
            "int_color":   self.cb_int_color.currentText(),
            "p_codes":     p_codes,
            "q_codes":     q_codes,
        }
        self._append(f"③ 더미 차량 주입: body={row['body_number']} commit={row['commit']} "
                     f"P={len(p_codes)} Q={len(q_codes)} int={row['int_color']} ext={row['ext_color']}")
        mw.on_mes_message({"type": "VS08", "row": row})

        # 카메라별 매핑값을 specs에 추가 주입 (camN_value)
        per_cam: dict[str, str] = {}
        for cam_idx, cb, sp in self._cam_rows:
            col = cb.currentText()
            val = self._resolve_column(row, col, sp.value())
            key = f"cam{cam_idx}_value"
            per_cam[key] = val
            self._append(f"  · CAM{cam_idx} ← {col}"
                         f"{f'[{sp.value()}]' if col.endswith('[i]') else ''} = {val!r}  (spec_key={key})")
        if per_cam:
            try:
                from app.core.vehicle_type import VehicleContext
                ctx = VehicleContext.instance()
                merged = dict(getattr(mw, "_current_specs", {}) or {})
                merged.update(per_cam)
                mw._current_specs = merged
                ctx.set_specs(merged)
            except Exception as e:
                self._append(f"  ⚠ per-cam specs 주입 실패: {e}")
        self._append(f"  → _current_commit={mw._current_commit}")

    @staticmethod
    def _resolve_column(row: dict, col: str, idx: int) -> str:
        if col == "p_codes[i]":
            arr = row.get("p_codes") or []
            return arr[idx] if 0 <= idx < len(arr) else ""
        if col == "q_codes[i]":
            arr = row.get("q_codes") or []
            return arr[idx] if 0 <= idx < len(arr) else ""
        v = row.get(col, "")
        return v if isinstance(v, str) else str(v)

    def _step4_inspect(self):
        mw = self._mw
        self._append("④ 검사 실행 (inspect_once)")
        try:
            if (getattr(mw.pipeline, "_cam_manager", None) is None
                    or getattr(mw.pipeline, "_judgement_engine", None) is None):
                mw.pipeline.initialize()
                mw._update_cam_indicators()
            frame = mw.pipeline.inspect_once()
            if frame is not None:
                self._append(
                    f"  → 결과={frame.final_result.value}  "
                    f"{frame.total_ms:.0f}ms  cams={len(frame.camera_frames)}"
                )
            else:
                self._append("  → frame=None")
        except Exception as e:
            self._append(f"  ⚠ 예외: {e}")
            logger.error("auto_test inspect", exc_info=True)

    def _step5_send(self):
        """결과 전송은 _on_frame_ready 내부에서 자동 처리되므로
        여기서는 수동 더미 VS03만 한 번 더 쏴본다."""
        mw = self._mw
        if not mw.mes_launcher:
            self._append("⑤ mes_launcher 없음 — 스킵")
            return
        body = self.ed_body.text().strip()
        ts = datetime.now().strftime("%Y%m%d%H%M%S")
        try:
            mw.mes_launcher.send_vs03(body, "OK", "V01", ts)
            self._append(f"⑤ VS03 전송 (body={body} OK V01 {ts})")
        except Exception as e:
            self._append(f"  ⚠ VS03 실패: {e}")

    def _step6_wait(self):
        mw = self._mw
        if mw._thread and mw._thread.isRunning():
            mw._lbl_status.setText("⏳ 트리거 대기 중")
            self._append("⑥ 트리거 대기 상태로 복귀")
        else:
            self._append("⑥ 검사 스레드 미실행 — '검사 시작'을 먼저 누르세요")

    # ── 전체 시나리오 ──────────────────────────────────────────────
    def _run_scenario(self):
        self._append("═══ 전체 시나리오 시작 ═══")
        steps = [
            (0,    self._step1_trigger),
            (200,  self._step2_lookup),
            (400,  self._step3_inject),
            (700,  self._step4_inspect),
            (1500, self._step5_send),
            (1700, self._step6_wait),
            (1800, lambda: self._append("═══ 시나리오 종료 ═══")),
        ]
        for delay, fn in steps:
            QTimer.singleShot(delay, fn)
