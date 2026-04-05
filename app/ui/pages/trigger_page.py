"""
app/ui/pages/trigger_page.py
트리거 설정 탭 — DIO 접점 / 거리 센서 / 소프트웨어

주요 기능:
- 왼쪽 목록: 드래그로 트리거 순서 변경
- DIO 패널: 4×8 = 32개 접점 그리드 (3-상태 토글)
    회색  = 미사용
    주황  = 사전조건 접점  (이 접점들이 ON 상태여야 트리거 준비)
    초록  = 트리거 접점    (이 접점 엣지가 오면 트리거)
"""
from __future__ import annotations
import uuid
from dataclasses import asdict

from PySide6.QtCore import Qt, Signal, QMimeData
from PySide6.QtGui import QDrag, QColor
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QListWidget, QListWidgetItem,
    QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QFrame, QSplitter, QStackedWidget, QMessageBox,
    QAbstractItemView, QGroupBox, QScrollArea, QSizePolicy,
)

from app.core.recipe import TriggerItem

# ─────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────
_TYPE_LABELS = [
    ("소프트웨어 (수동/프로그램)", "software"),
    ("DIO 접점",                  "dio"),
    ("거리 센서",                 "distance"),
]
_TYPE_VALUES    = [v for _, v in _TYPE_LABELS]

_DIO_PROTO_LABELS  = [
    "Advantech DAQNavi (PCI/USB)",   # PCI-1730U, USB-4750 등
    "Modbus TCP",
    "Modbus RTU",
    "디지털 직접 입력 (시리얼)",
]
_DIO_PROTO_VALUES  = ["advantech_usb", "modbus_tcp", "modbus_rtu", "digital_in"]
_EDGE_LABELS       = ["상승 엣지 (OFF→ON)", "하강 엣지 (ON→OFF)"]
_EDGE_VALUES       = ["rising", "falling"]
_DIST_PROTO_LABELS = ["시리얼 (RS-232/485)", "TCP"]
_DIST_PROTO_VALUES = ["serial", "tcp"]
_DIST_DIR_LABELS   = ["방향 무관", "증가 방향", "감소 방향"]
_DIST_DIR_VALUES   = ["any", "rising", "falling"]

# DIO 그리드
_DIO_TOTAL   = 32   # 총 접점 수
_DIO_COLS    = 8    # 열 수
_DIO_ROWS    = _DIO_TOTAL // _DIO_COLS   # 4행

# 접점 상태
_ST_NONE    = 0   # 미사용 — 회색
_ST_PREREQ  = 1   # 사전조건 — 주황
_ST_TRIGGER = 2   # 트리거 — 초록

# (config_state, live_on) 조합별 스타일
_BTN_STYLE: dict[tuple, str] = {
    # live OFF
    (_ST_NONE,    False): "QPushButton{background:#2d2d2d; color:#888;   border:1px solid #444;   border-radius:4px;}",
    (_ST_PREREQ,  False): "QPushButton{background:#7a4000; color:#ffcc80; border:1px solid #cc7700; border-radius:4px; font-weight:600;}",
    (_ST_TRIGGER, False): "QPushButton{background:#0a4a1a; color:#80ffaa; border:1px solid #00bb44; border-radius:4px; font-weight:700;}",
    # live ON
    (_ST_NONE,    True):  "QPushButton{background:#003366; color:#99ccff; border:2px solid #3399ff; border-radius:4px; font-weight:600;}",
    (_ST_PREREQ,  True):  "QPushButton{background:#cc6600; color:#fff3cc; border:2px solid #ffaa00; border-radius:4px; font-weight:700;}",
    (_ST_TRIGGER, True):  "QPushButton{background:#00aa33; color:#ccffdd; border:2px solid #00ff66; border-radius:4px; font-weight:700;}",
}

# 단축 조회용 (live_on=False 기본값, 구버전 호환)
def _btn_style(cfg_state: int, live_on: bool = False) -> str:
    return _BTN_STYLE.get((cfg_state, live_on),
                          _BTN_STYLE[(_ST_NONE, False)])


# ─────────────────────────────────────────────
# 드래그 가능한 리스트
# ─────────────────────────────────────────────
class _DragList(QListWidget):
    """내부 드래그로 순서 변경 가능한 리스트."""
    order_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setStyleSheet(
            "QListWidget{border:1px solid #333; border-radius:4px;}"
            "QListWidget::item{padding:8px 12px; font-size:13px;}"
            "QListWidget::item:selected{background:#2a2a3a; color:#aaa9fc;}"
        )

    def dropEvent(self, event):
        super().dropEvent(event)
        self.order_changed.emit()


# ─────────────────────────────────────────────
# TriggerPage
# ─────────────────────────────────────────────
class TriggerPage(QWidget):
    """
    Signal:
        triggers_changed(list[dict]): 적용 버튼 클릭 시 직렬화된 TriggerItem 목록
    """
    triggers_changed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[TriggerItem] = []
        self._current_id: str = ""
        self._cam_count: int = 4
        self._btn_states: list[int] = [_ST_NONE] * _DIO_TOTAL  # DIO 버튼 설정 상태
        self._live_states: dict[str, dict[int, bool]] = {}       # {trigger_id: {ch: bool}}
        self._build_ui()

    # ── 외부 API ──────────────────────────────
    def load_triggers(self, trigger_dicts: list, cam_count: int = 4):
        """VehicleType.triggers (list[dict]) 로 화면 갱신."""
        self._cam_count = max(cam_count, 1)
        known = {f.name for f in TriggerItem.__dataclass_fields__.values()}
        self._items = []
        for d in trigger_dicts:
            kw = {k: v for k, v in d.items() if k in known}
            # 구버전 호환: dio_channel / dio_required_contacts 마이그레이션
            if "dio_channel" in d and "dio_trigger_channels" not in d:
                kw["dio_trigger_channels"] = [d["dio_channel"]]
            self._items.append(TriggerItem(**kw))
        self._refresh_list()

    def current_triggers(self) -> list[dict]:
        return [asdict(t) for t in self._items]

    def update_live_states(self, trigger_id: str, states: dict):
        """DIO 채널 상태 갱신 — 에뮬레이터/하드웨어 모두 이 경로로 들어옴."""
        self._live_states[trigger_id] = {int(k): bool(v) for k, v in states.items()}
        # 현재 선택된 트리거가 아니어도 저장은 함; 그리드는 현재 선택만 갱신
        if self._dio_btns:
            self._update_dio_grid()

    def clear_live_states(self):
        """검사 정지 시 실시간 상태 초기화."""
        self._live_states.clear()
        if self._dio_btns:
            self._update_dio_grid()

    # ── UI 구성 ───────────────────────────────
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([260, 940])
        root.addWidget(splitter)

    # ── 왼쪽: 순서 변경 가능한 목록 ──────────
    def _build_left(self) -> QWidget:
        w = QWidget()
        w.setMaximumWidth(280)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 8, 12)
        lay.setSpacing(6)

        hdr = QLabel("트리거 목록")
        hdr.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        lay.addWidget(hdr)

        hint = QLabel("↕ 드래그로 실행 순서 변경")
        hint.setStyleSheet("font-size:11px; color:#666;")
        lay.addWidget(hint)

        self._list = _DragList()
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._list.order_changed.connect(self._on_list_reordered)
        lay.addWidget(self._list, stretch=1)

        btn_row = QHBoxLayout()
        btn_add = QPushButton("+ 추가")
        btn_add.clicked.connect(self._add_trigger)
        btn_del = QPushButton("삭제")
        btn_del.clicked.connect(self._delete_trigger)
        btn_row.addWidget(btn_add)
        btn_row.addWidget(btn_del)
        lay.addLayout(btn_row)

        return w

    # ── 오른쪽: 상세 설정 ─────────────────────
    def _build_right(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        # 공통 설정
        common = QGroupBox("공통 설정")
        cf = QFormLayout(common)
        cf.setSpacing(8)

        self._edit_name    = QLineEdit()
        self._chk_enabled  = QCheckBox("활성화")
        self._chk_enabled.setChecked(True)
        self._cmb_type     = QComboBox()
        for label, _ in _TYPE_LABELS:
            self._cmb_type.addItem(label)
        self._edit_cameras = QLineEdit()
        self._edit_cameras.setPlaceholderText("예: 0,2  (빈칸=전체 카메라)")

        cf.addRow("이름:",        self._edit_name)
        cf.addRow("",             self._chk_enabled)
        cf.addRow("트리거 타입:", self._cmb_type)
        cf.addRow("카메라 할당:", self._edit_cameras)
        lay.addWidget(common)

        # 타입별 스택
        self._type_stack = QStackedWidget()
        self._type_stack.addWidget(self._build_software_pane())  # 0
        self._type_stack.addWidget(self._build_dio_pane())        # 1
        self._type_stack.addWidget(self._build_dist_pane())       # 2
        self._cmb_type.currentIndexChanged.connect(self._type_stack.setCurrentIndex)
        lay.addWidget(self._type_stack)

        lay.addStretch()

        # 저장 확인 메시지 레이블
        self._lbl_save_status = QLabel("")
        self._lbl_save_status.setStyleSheet("font-size:11px; color:#4caf50;")
        self._lbl_save_status.setWordWrap(True)
        lay.addWidget(self._lbl_save_status)

        # 저장 버튼
        btn_row = QHBoxLayout()
        btn_apply = QPushButton("저장")
        btn_apply.setMinimumWidth(100)
        btn_apply.clicked.connect(self._apply)
        btn_row.addStretch()
        btn_row.addWidget(btn_apply)
        lay.addLayout(btn_row)

        scroll.setWidget(inner)
        return scroll

    # ── 소프트웨어 패널 ────────────────────────
    def _build_software_pane(self) -> QWidget:
        g = QGroupBox("소프트웨어 트리거")
        lay = QVBoxLayout(g)
        lbl = QLabel(
            "이 트리거는 UI의 '단일 검사' 버튼 또는\n"
            "외부 소프트웨어 호출로 트리거됩니다.\n"
            "별도 하드웨어 설정이 필요 없습니다."
        )
        lbl.setStyleSheet("color:#888; font-size:12px;")
        lay.addWidget(lbl)
        return g

    # ── DIO 패널 ───────────────────────────────
    def _build_dio_pane(self) -> QWidget:
        outer = QWidget()
        vlay  = QVBoxLayout(outer)
        vlay.setContentsMargins(0, 0, 0, 0)
        vlay.setSpacing(10)

        # ── 통신 설정 ──────────────────────────
        comm = QGroupBox("통신 설정")
        f    = QFormLayout(comm)
        f.setSpacing(8)

        self._dio_protocol = QComboBox()
        for lbl in _DIO_PROTO_LABELS:
            self._dio_protocol.addItem(lbl)
        self._dio_port = QLineEdit()
        self._dio_port.setPlaceholderText(
            "Advantech: PCI-1730U,BID#0  |  Modbus TCP: 192.168.1.10:502  |  RTU/시리얼: COM3"
        )
        self._dio_protocol.currentIndexChanged.connect(self._on_dio_proto_changed)
        self._dio_edge = QComboBox()
        for lbl in _EDGE_LABELS:
            self._dio_edge.addItem(lbl)
        self._dio_debounce = QSpinBox()
        self._dio_debounce.setRange(0, 10000)
        self._dio_debounce.setSuffix(" ms")
        self._dio_debounce.setValue(10)

        f.addRow("프로토콜:",  self._dio_protocol)
        f.addRow("포트/주소:", self._dio_port)
        f.addRow("감지 엣지:", self._dio_edge)
        f.addRow("디바운스:",  self._dio_debounce)
        vlay.addWidget(comm)

        # ── 접점 그리드 ────────────────────────
        grid_grp = QGroupBox("접점 선택  (클릭: 미사용 → 사전조건 → 트리거 → 미사용)")
        grid_vlay = QVBoxLayout(grid_grp)
        grid_vlay.setSpacing(6)

        # 범례
        legend = QHBoxLayout()
        def _leg(color: str, text: str) -> QLabel:
            l = QLabel(f"  ■ {text}  ")
            l.setStyleSheet(f"color:{color}; font-size:12px;")
            return l
        legend.addWidget(_leg("#888888", "미사용"))
        legend.addWidget(_leg("#ffcc80", "사전조건"))
        legend.addWidget(_leg("#80ffaa", "트리거"))
        legend.addWidget(_leg("#99ccff", "실시간 ON (파란불)"))
        legend.addStretch()
        grid_vlay.addLayout(legend)

        # 버튼 그리드
        grid_w  = QWidget()
        grid_lay = QGridLayout(grid_w)
        grid_lay.setSpacing(4)
        grid_lay.setContentsMargins(4, 4, 4, 4)

        self._dio_btns: list[QPushButton] = []
        for idx in range(_DIO_TOTAL):
            row = idx // _DIO_COLS
            col = idx % _DIO_COLS
            btn = QPushButton(str(idx + 1))
            btn.setFixedSize(44, 44)
            btn.setCheckable(False)
            btn.clicked.connect(lambda _, i=idx: self._on_dio_btn_clicked(i))
            self._dio_btns.append(btn)
            grid_lay.addWidget(btn, row, col)

        self._btn_states = [_ST_NONE] * _DIO_TOTAL
        grid_vlay.addWidget(grid_w)

        # 현재 선택 요약
        self._lbl_dio_summary = QLabel("접점 미선택")
        self._lbl_dio_summary.setStyleSheet("font-size:11px; color:#aaa;")
        self._lbl_dio_summary.setWordWrap(True)
        grid_vlay.addWidget(self._lbl_dio_summary)
        self._update_dio_grid()   # 레이블 생성 후 초기 상태 적용

        # 초기화 버튼
        btn_clear = QPushButton("전체 초기화")
        btn_clear.setMaximumWidth(110)
        btn_clear.clicked.connect(self._clear_dio_grid)
        grid_vlay.addWidget(btn_clear, alignment=Qt.AlignRight)

        vlay.addWidget(grid_grp)
        return outer

    # ── 거리 센서 패널 ─────────────────────────
    def _build_dist_pane(self) -> QWidget:
        g = QGroupBox("거리 센서 설정")
        f = QFormLayout(g)
        f.setSpacing(8)

        self._dist_protocol = QComboBox()
        for lbl in _DIST_PROTO_LABELS:
            self._dist_protocol.addItem(lbl)
        self._dist_protocol.currentIndexChanged.connect(self._on_dist_proto_changed)

        self._dist_port = QLineEdit()
        self._dist_port.setPlaceholderText("시리얼: COM4 / /dev/ttyUSB1   TCP: 192.168.1.20:9000")

        self._dist_baud = QComboBox()
        for b in ["9600", "19200", "38400", "57600", "115200"]:
            self._dist_baud.addItem(b)
        self._lbl_baud = QLabel("보드레이트:")

        self._dist_threshold = QDoubleSpinBox()
        self._dist_threshold.setRange(-99999, 99999)
        self._dist_threshold.setDecimals(2)
        self._dist_threshold.setSuffix(" mm")

        self._dist_window = QDoubleSpinBox()
        self._dist_window.setRange(0.01, 9999)
        self._dist_window.setDecimals(2)
        self._dist_window.setValue(5.0)
        self._dist_window.setSuffix(" mm")
        self._dist_window.setToolTip("threshold ± window 범위 안으로 들어오면 트리거")

        self._dist_direction = QComboBox()
        for lbl in _DIST_DIR_LABELS:
            self._dist_direction.addItem(lbl)

        f.addRow("통신 방식:",   self._dist_protocol)
        f.addRow("포트/주소:",   self._dist_port)
        f.addRow(self._lbl_baud, self._dist_baud)
        f.addRow("임계 거리:",   self._dist_threshold)
        f.addRow("허용 범위 ±:", self._dist_window)
        f.addRow("진입 방향:",   self._dist_direction)
        return g

    # ── DIO 그리드 조작 ────────────────────────
    def _on_dio_btn_clicked(self, idx: int):
        self._btn_states[idx] = (self._btn_states[idx] + 1) % 3
        self._update_dio_grid()

    def _update_dio_grid(self):
        live = self._live_states.get(self._current_id, {})
        for idx, btn in enumerate(self._dio_btns):
            cfg   = self._btn_states[idx]
            on    = live.get(idx, False)
            btn.setStyleSheet(_btn_style(cfg, on))
            # 툴팁: 실시간 상태 표시
            if on:
                btn.setToolTip(f"접점 {idx + 1}번 — ON ●")
            else:
                btn.setToolTip(f"접점 {idx + 1}번")
        # 요약 텍스트
        prereq  = [str(i + 1) for i, s in enumerate(self._btn_states) if s == _ST_PREREQ]
        trigger = [str(i + 1) for i, s in enumerate(self._btn_states) if s == _ST_TRIGGER]
        live_on = sorted(i + 1 for i, v in live.items() if v)
        parts = []
        if prereq:
            parts.append(f"사전조건: {', '.join(prereq)}번")
        if trigger:
            parts.append(f"트리거: {', '.join(trigger)}번")
        summary = "  →  ".join(parts) if parts else "접점 미선택"
        if live_on:
            summary += f"   |   현재 ON: {', '.join(str(n) for n in live_on)}번"
        self._lbl_dio_summary.setText(summary)

    def _clear_dio_grid(self):
        self._btn_states = [_ST_NONE] * _DIO_TOTAL
        self._update_dio_grid()

    def _set_dio_grid_from_item(self, t: TriggerItem):
        self._btn_states = [_ST_NONE] * _DIO_TOTAL
        for ch in t.dio_prereq_channels:
            if 0 <= ch < _DIO_TOTAL:
                self._btn_states[ch] = _ST_PREREQ
        for ch in t.dio_trigger_channels:
            if 0 <= ch < _DIO_TOTAL:
                self._btn_states[ch] = _ST_TRIGGER
        self._update_dio_grid()

    # ── 목록 관리 ─────────────────────────────
    def _refresh_list(self):
        self._list.blockSignals(True)
        self._list.clear()
        for t in self._items:
            icon = {"dio": "⚡", "distance": "📏", "software": "🖱"}.get(t.type, "•")
            en   = "ON" if t.enabled else "OFF"
            item = QListWidgetItem(f"[{en}] {icon} {t.name or t.id}")
            item.setData(Qt.UserRole, t.id)
            self._list.addItem(item)
        self._list.blockSignals(False)
        if self._items:
            self._list.setCurrentRow(0)
            self._on_row_changed(0)
        else:
            self._current_id = ""

    def _on_row_changed(self, row: int):
        if not (0 <= row < len(self._items)):
            return
        t = self._items[row]
        self._current_id = t.id
        self._load_to_form(t)

    def _on_list_reordered(self):
        """드래그 후 _items 순서를 리스트 순서에 맞게 재정렬."""
        id_order = [self._list.item(i).data(Qt.UserRole)
                    for i in range(self._list.count())]
        id_map   = {t.id: t for t in self._items}
        self._items = [id_map[tid] for tid in id_order if tid in id_map]

    # ── 폼 로드 / 저장 ───────────────────────
    def _load_to_form(self, t: TriggerItem):
        self._edit_name.setText(t.name)
        self._chk_enabled.setChecked(t.enabled)

        idx = _TYPE_VALUES.index(t.type) if t.type in _TYPE_VALUES else 0
        self._cmb_type.setCurrentIndex(idx)
        self._edit_cameras.setText(",".join(str(i) for i in t.camera_indices))

        # DIO
        di = _DIO_PROTO_VALUES.index(t.dio_protocol) if t.dio_protocol in _DIO_PROTO_VALUES else 0
        self._dio_protocol.setCurrentIndex(di)
        self._dio_port.setText(t.dio_port)
        ei = _EDGE_VALUES.index(t.dio_edge) if t.dio_edge in _EDGE_VALUES else 0
        self._dio_edge.setCurrentIndex(ei)
        self._dio_debounce.setValue(t.dio_debounce_ms)
        self._set_dio_grid_from_item(t)

        # Distance
        pi = _DIST_PROTO_VALUES.index(t.dist_protocol) if t.dist_protocol in _DIST_PROTO_VALUES else 0
        self._dist_protocol.setCurrentIndex(pi)
        self._dist_port.setText(t.dist_port)
        bi = self._dist_baud.findText(str(t.dist_baudrate))
        if bi >= 0:
            self._dist_baud.setCurrentIndex(bi)
        self._dist_threshold.setValue(t.dist_threshold_mm)
        self._dist_window.setValue(t.dist_window_mm)
        di2 = _DIST_DIR_VALUES.index(t.dist_direction) if t.dist_direction in _DIST_DIR_VALUES else 0
        self._dist_direction.setCurrentIndex(di2)

    def _read_from_form(self) -> TriggerItem | None:
        if not self._current_id:
            return None
        t = next((x for x in self._items if x.id == self._current_id), None)
        if t is None:
            return None

        t.name    = self._edit_name.text().strip() or t.id
        t.enabled = self._chk_enabled.isChecked()
        t.type    = _TYPE_VALUES[self._cmb_type.currentIndex()]

        raw_cams = self._edit_cameras.text().strip()
        if raw_cams:
            try:
                t.camera_indices = [int(x.strip()) for x in raw_cams.split(",") if x.strip()]
            except ValueError:
                QMessageBox.warning(self, "입력 오류",
                                    "카메라 할당: 숫자를 쉼표로 구분해 입력하세요.\n예: 0,2")
                return None
        else:
            t.camera_indices = []

        # DIO
        t.dio_protocol        = _DIO_PROTO_VALUES[self._dio_protocol.currentIndex()]
        t.dio_port            = self._dio_port.text().strip()
        t.dio_edge            = _EDGE_VALUES[self._dio_edge.currentIndex()]
        t.dio_debounce_ms     = self._dio_debounce.value()
        t.dio_prereq_channels  = [i for i, s in enumerate(self._btn_states) if s == _ST_PREREQ]
        t.dio_trigger_channels = [i for i, s in enumerate(self._btn_states) if s == _ST_TRIGGER]

        # Distance
        t.dist_protocol     = _DIST_PROTO_VALUES[self._dist_protocol.currentIndex()]
        t.dist_port         = self._dist_port.text().strip()
        t.dist_baudrate     = int(self._dist_baud.currentText())
        t.dist_threshold_mm = self._dist_threshold.value()
        t.dist_window_mm    = self._dist_window.value()
        t.dist_direction    = _DIST_DIR_VALUES[self._dist_direction.currentIndex()]

        return t

    # ── CRUD ──────────────────────────────────
    def _add_trigger(self):
        t = TriggerItem(id=uuid.uuid4().hex[:8], name="새 트리거")
        self._items.append(t)
        self._refresh_list()
        self._list.setCurrentRow(len(self._items) - 1)

    def _delete_trigger(self):
        row = self._list.currentRow()
        if not (0 <= row < len(self._items)):
            return
        name = self._items[row].name or self._items[row].id
        if QMessageBox.question(
            self, "삭제 확인", f"'{name}' 트리거를 삭제하시겠습니까?",
            QMessageBox.Yes | QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self._items.pop(row)
        self._current_id = ""
        self._refresh_list()

    def _apply(self):
        # 변경 전 스냅샷 (changelog 비교용)
        old_t = next((x for x in self._items if x.id == self._current_id), None)
        old_dict = asdict(old_t) if old_t else {}

        t = self._read_from_form()
        if t is None:
            return

        # 변경 내용 파악 (사람이 읽기 쉬운 필드명 매핑)
        _LABELS = {
            "name": "이름", "enabled": "활성화", "type": "타입",
            "camera_indices": "카메라",
            "dio_protocol": "DIO 프로토콜", "dio_port": "포트/주소",
            "dio_edge": "감지 엣지", "dio_debounce_ms": "디바운스",
            "dio_prereq_channels": "사전조건 채널",
            "dio_trigger_channels": "트리거 채널",
            "dist_protocol": "거리 통신", "dist_port": "거리 포트",
            "dist_threshold_mm": "임계거리", "dist_window_mm": "허용범위",
            "dist_direction": "진입방향",
        }
        new_dict = asdict(t)
        changed = [lbl for key, lbl in _LABELS.items()
                   if old_dict.get(key) != new_dict.get(key)]

        self._refresh_list()
        for i, item in enumerate(self._items):
            if item.id == t.id:
                self._list.blockSignals(True)
                self._list.setCurrentRow(i)
                self._list.blockSignals(False)
                break
        self.triggers_changed.emit(self.current_triggers())

        # 저장 확인 메시지
        if changed:
            self._lbl_save_status.setText(
                f"✅ 저장됨  [{', '.join(changed)} 변경]"
            )
        else:
            self._lbl_save_status.setText("✅ 저장됨 (변경 없음)")
        self._lbl_save_status.setStyleSheet("font-size:11px; color:#4caf50;")

    # ── DIO 프로토콜 변경 시 힌트 업데이트 ───────
    def _on_dio_proto_changed(self, idx: int):
        hints = {
            "advantech_usb": "PCI-1730U,BID#0  또는  USB-4750,BID#0  (BID#N: 슬롯/연결 순서)",
            "modbus_tcp":    "192.168.1.10:502  (IP:포트, 기본 포트 502)",
            "modbus_rtu":    "COM3  또는  /dev/ttyUSB0  (RS-485 직렬 포트)",
            "digital_in":    "COM4  또는  /dev/ttyUSB1  (ASCII 출력 시리얼)",
        }
        proto = _DIO_PROTO_VALUES[idx] if idx < len(_DIO_PROTO_VALUES) else ""
        self._dio_port.setPlaceholderText(hints.get(proto, ""))

    # ── 보드레이트 행 표시/숨김 ────────────────
    def _on_dist_proto_changed(self, idx: int):
        show = (_DIST_PROTO_VALUES[idx] == "serial")
        self._lbl_baud.setVisible(show)
        self._dist_baud.setVisible(show)
