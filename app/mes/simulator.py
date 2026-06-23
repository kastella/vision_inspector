"""
app/mes/simulator.py
SDOP 서버 시뮬레이터 — 통신 테스트 전용 독립 실행 모듈

실행:
    python -m app.mes.simulator

기능:
  - PORT 6050/6051 두 채널로 서버 Listen
  - 버튼으로 VS98(KA), VS01(서열), VS17(이미지요청), VS04(응답), VS06(응답) 수동 전송
  - 자동 KeepAlive (1초마다 VS98)
  - VISION 클라이언트가 보내는 VS99/VS02/VS03/VS05 로그 표시
  - 더미 CSV 로드 → VS09 수신 시 VS08 자동응답 (커밋 순차 전송)
"""
from __future__ import annotations
import csv
import os
import sys
import socket
import signal
import threading
import logging
import struct
from datetime import datetime
from pathlib import Path

# 프로젝트 루트 경로 추가 (단독 실행 지원)
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLabel, QPushButton, QFrame, QSplitter,
    QFormLayout, QLineEdit, QSpinBox, QCheckBox, QGroupBox,
)
from PySide6.QtCore import Qt, Signal, QObject, QTimer
from PySide6.QtGui import QFont, QTextCursor

from app.mes.protocol import (
    HEADER_SIZE, Header, MesMessage, MsgId,
    parse_header, parse_vs06, parse_vs09,
    build_vs08_payload,
)
from app.mes.sequence_manager import SequenceRow, CODE_SEP

logger = logging.getLogger("sdop-sim")
MAX_LOG_LINES = 2000


# ─────────────────────────────────────────────
# TCP 서버 워커
# ─────────────────────────────────────────────
class ServerWorker:
    """
    한 포트를 listen하고 단일 클라이언트와 연결 유지.
    on_message(msg): 바이너리 메시지 수신
    on_client(connected): 클라이언트 연결/해제
    """
    def __init__(self, name: str, port: int,
                 on_message, on_client, on_error):
        self.name       = name
        self.port       = port
        self.on_message = on_message
        self.on_client  = on_client
        self.on_error   = on_error

        self._srv: socket.socket | None  = None
        self._cli: socket.socket | None  = None
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"sim-{name}")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._close_client()
        self._close_server()
        self._thread.join(timeout=3.0)

    def send(self, data: bytes):
        with self._lock:
            if self._cli is None:
                self.on_error(f"[{self.name}] 클라이언트 미연결")
                return False
            try:
                self._cli.sendall(data)
                return True
            except Exception as e:
                self.on_error(f"[{self.name}] 전송 오류: {e}")
                self._close_client()
                return False

    @property
    def connected(self) -> bool:
        return self._cli is not None

    def _run(self):
        while not self._stop.is_set():
            if not self._bind():
                self._stop.wait(2.0)
                continue
            while not self._stop.is_set():
                try:
                    self._srv.settimeout(1.0)
                    cli, addr = self._srv.accept()
                    cli.settimeout(1.0)
                    with self._lock:
                        self._cli = cli
                    self.on_client(True, f"{addr[0]}:{addr[1]}")
                    self._recv_loop()
                except socket.timeout:
                    continue
                except Exception as e:
                    self.on_error(f"[{self.name}] accept 오류: {e}")
                    break
            self._close_server()

    def _bind(self) -> bool:
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", self.port))
            srv.listen(1)
            self._srv = srv
            logger.info(f"[{self.name}] listen :{self.port}")
            return True
        except Exception as e:
            self.on_error(f"[{self.name}] bind 실패 :{self.port}: {e}")
            return False

    def _recv_loop(self):
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self._cli.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while len(buf) >= HEADER_SIZE:
                    hdr = parse_header(buf)
                    if hdr is None or len(buf) < hdr.length:
                        break
                    payload = buf[HEADER_SIZE:hdr.length]
                    buf = buf[hdr.length:]
                    self.on_message(MesMessage(header=hdr, payload=payload))
            except socket.timeout:
                continue
            except Exception as e:
                self.on_error(f"[{self.name}] 수신 오류: {e}")
                break
        self._close_client()

    def _close_client(self):
        with self._lock:
            if self._cli:
                try: self._cli.close()
                except Exception: pass
                self._cli = None
        self.on_client(False, "")

    def _close_server(self):
        if self._srv:
            try: self._srv.close()
            except Exception: pass
            self._srv = None


# ─────────────────────────────────────────────
# VS01 서열정보 payload 빌더 (테스트용)
# ─────────────────────────────────────────────
def _make_vs01_payload(body_number: str, options: str,
                       int_color: str, ext_color: str,
                       alc_codes: list[str], commit: str) -> bytes:
    body = body_number.encode("ascii").ljust(10, b" ")[:10]
    opts = options.encode("ascii").ljust(219, b" ")[:219]
    ic   = int_color.encode("ascii").ljust(3, b" ")[:3]
    ec   = ext_color.encode("ascii").ljust(3, b" ")[:3]
    alc  = b"".join(c.encode("ascii").ljust(8, b" ")[:8] for c in alc_codes)
    cm   = commit.encode("ascii").ljust(4, b" ")[:4]
    return body + opts + ic + ec + alc + cm


def _make_packet(msg_id: str, payload: bytes = b"") -> bytes:
    total = HEADER_SIZE + len(payload)
    hdr = Header(length=total, msg_id=msg_id,
                 blk_size=len(payload),
                 blk_count=1 if payload else 0)
    return hdr.pack() + payload


# ─────────────────────────────────────────────
# 더미 CSV 로더
# ─────────────────────────────────────────────
def load_dummy_csv(path: Path) -> tuple[list[SequenceRow], dict[str, SequenceRow]]:
    """CSV → (순서대로 리스트, commit→row 딕셔너리)."""
    rows: list[SequenceRow] = []
    by_commit: dict[str, SequenceRow] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            row = SequenceRow.from_csv_dict(d)
            rows.append(row)
            if row.commit:
                by_commit[row.commit] = row
    return rows, by_commit


# ─────────────────────────────────────────────
# 브리지 (스레드 → UI 시그널)
# ─────────────────────────────────────────────
class _Bridge(QObject):
    ctrl_msg  = Signal(object)
    data_msg  = Signal(object)
    ctrl_cli  = Signal(bool, str)
    data_cli  = Signal(bool, str)
    err_msg   = Signal(str)
    dummy_sent = Signal(int, str, str)   # index, body_number, commit


# ─────────────────────────────────────────────
# 메인 윈도우
# ─────────────────────────────────────────────
class SimulatorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SDOP 시뮬레이터 (테스트용)")
        self.resize(1200, 750)

        self._bridge = _Bridge()
        self._rx = 0
        self._tx = 0
        self._ka_timer = QTimer(self)
        self._ka_timer.timeout.connect(self._send_keepalive)

        # 더미 CSV 상태
        self._dummy_rows: list[SequenceRow] = []
        self._dummy_by_commit: dict[str, SequenceRow] = {}
        self._dummy_index: int = 0          # 순차 전송 포인터
        self._auto_respond: bool = False    # VS09 자동응답 여부

        self._build_ui()
        self._connect_signals()
        self._try_load_default_csv()

        # 서버 시작 (기본 포트)
        self._ctrl_srv: ServerWorker | None = None
        self._data_srv: ServerWorker | None = None
        self._start_servers()
        # 기본값: 자동 KeepAlive 활성화
        self._chk_ka.setChecked(True)

    # ─────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        # 상태
        sr = QHBoxLayout()
        self._lbl_ctrl = QLabel("● CTRL(6050): 대기")
        self._lbl_data = QLabel("● DATA(6051): 대기")
        self._lbl_rx = QLabel("RX:0")
        self._lbl_tx = QLabel("TX:0")
        for l in (self._lbl_ctrl, self._lbl_data):
            l.setStyleSheet("color:#f85149;font-weight:700;")
        sr.addWidget(self._lbl_ctrl)
        sr.addSpacing(12)
        sr.addWidget(self._lbl_data)
        sr.addSpacing(12)
        sr.addWidget(self._lbl_rx)
        sr.addWidget(self._lbl_tx)
        sr.addStretch()
        root.addLayout(sr)

        # 스플리터: 로그 | 제어
        split = QSplitter(Qt.Horizontal)

        # 로그
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        font = QFont("Menlo, Monaco, Courier New", 9)
        font.setStyleHint(QFont.Monospace)
        self._log.setFont(font)
        self._log.setStyleSheet(
            "background:#0d1117;color:#c9d1d9;border:1px solid #30363d;")

        lw = QWidget()
        lv = QVBoxLayout(lw)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self._log)
        btn_clear = QPushButton("로그 지우기")
        btn_clear.clicked.connect(self._log.clear)
        lv.addWidget(btn_clear)
        split.addWidget(lw)

        # 제어 패널
        split.addWidget(self._build_control_panel())
        split.setSizes([750, 450])
        root.addWidget(split, 1)

    def _build_control_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)

        # ── 포트 설정 ─────────────────────────
        gp_port = QGroupBox("포트 설정")
        pf = QFormLayout(gp_port)
        self._spin_ctrl = QSpinBox()
        self._spin_ctrl.setRange(1, 65535)
        self._spin_ctrl.setValue(6050)
        self._spin_data = QSpinBox()
        self._spin_data.setRange(1, 65535)
        self._spin_data.setValue(6051)
        btn_rebind = QPushButton("재시작")
        btn_rebind.clicked.connect(self._restart_servers)
        pf.addRow("CTRL:", self._spin_ctrl)
        pf.addRow("DATA:", self._spin_data)
        pf.addRow("", btn_rebind)
        layout.addWidget(gp_port)

        # ── KeepAlive ────────────────────────
        gp_ka = QGroupBox("KeepAlive (VS98)")
        kv = QVBoxLayout(gp_ka)
        row = QHBoxLayout()
        self._chk_ka = QCheckBox("자동 전송")
        self._spin_ka = QSpinBox()
        self._spin_ka.setRange(100, 10000)
        self._spin_ka.setValue(1000)
        self._spin_ka.setSuffix(" ms")
        self._chk_ka.toggled.connect(self._toggle_keepalive)
        row.addWidget(self._chk_ka)
        row.addWidget(self._spin_ka)
        btn_ka = QPushButton("VS98 1회 전송")
        btn_ka.clicked.connect(self._send_keepalive)
        kv.addLayout(row)
        kv.addWidget(btn_ka)
        layout.addWidget(gp_ka)

        # ── VS01 서열정보 ────────────────────
        gp_vs01 = QGroupBox("VS01 서열정보 전송")
        vf = QFormLayout(gp_vs01)
        self._e_body  = QLineEdit("TH1234567 ")
        self._e_opts  = QLineEdit("P001A001Q1010001")
        self._e_ic    = QLineEdit("BLK")
        self._e_ec    = QLineEdit("WHT")
        self._e_alc   = QLineEdit("P001A001,Q1010001")
        self._e_commit= QLineEdit("0001")
        vf.addRow("바디넘버(10):", self._e_body)
        vf.addRow("219옵션:", self._e_opts)
        vf.addRow("내장컬러(3):", self._e_ic)
        vf.addRow("외장컬러(3):", self._e_ec)
        vf.addRow("ALC(쉼표구분):", self._e_alc)
        vf.addRow("커밋(4):", self._e_commit)
        btn_vs01 = QPushButton("VS01 전송")
        btn_vs01.clicked.connect(self._send_vs01)
        vf.addRow("", btn_vs01)
        layout.addWidget(gp_vs01)

        # ── VS17 이미지요청 / VS04 / VS06 ────
        gp_misc = QGroupBox("기타 메시지")
        mv = QVBoxLayout(gp_misc)
        btn_vs17 = QPushButton("VS17 이미지 요청 (CTRL)")
        btn_vs17.clicked.connect(lambda: self._send_simple("VS17", "ctrl"))
        btn_vs04 = QPushButton("VS04 판단결과 응답 (DATA)")
        btn_vs04.clicked.connect(lambda: self._send_simple("VS04", "data"))
        btn_vs06 = QPushButton("VS06 이미지 응답 (DATA)")
        btn_vs06.clicked.connect(self._send_vs06)
        mv.addWidget(btn_vs17)
        mv.addWidget(btn_vs04)
        mv.addWidget(btn_vs06)
        layout.addWidget(gp_misc)

        # ── 더미 CSV ─────────────────────────────
        gp_dummy = QGroupBox("더미 서열 CSV (VS09 자동응답)")
        dv = QVBoxLayout(gp_dummy)

        path_row = QHBoxLayout()
        self._e_csv_path = QLineEdit()
        self._e_csv_path.setPlaceholderText("data/dummy_sequence.csv")
        btn_browse = QPushButton("찾기")
        btn_browse.setFixedWidth(42)
        btn_browse.clicked.connect(self._browse_csv)
        path_row.addWidget(self._e_csv_path, 1)
        path_row.addWidget(btn_browse)
        dv.addLayout(path_row)

        load_row = QHBoxLayout()
        btn_load = QPushButton("CSV 로드")
        btn_load.clicked.connect(self._load_csv)
        self._lbl_csv_stat = QLabel("미로드")
        self._lbl_csv_stat.setStyleSheet("color:#f85149;")
        load_row.addWidget(btn_load)
        load_row.addWidget(self._lbl_csv_stat, 1)
        dv.addLayout(load_row)

        self._chk_auto = QCheckBox("VS09 수신 시 VS08 자동응답")
        self._chk_auto.toggled.connect(self._toggle_auto_respond)
        dv.addWidget(self._chk_auto)

        idx_row = QHBoxLayout()
        self._lbl_idx = QLabel("인덱스: -")
        btn_send_next = QPushButton("다음 VS08 전송")
        btn_send_next.clicked.connect(self._send_next_vs08)
        btn_reset_idx = QPushButton("리셋")
        btn_reset_idx.setFixedWidth(42)
        btn_reset_idx.clicked.connect(self._reset_dummy_index)
        idx_row.addWidget(self._lbl_idx, 1)
        idx_row.addWidget(btn_send_next)
        idx_row.addWidget(btn_reset_idx)
        dv.addLayout(idx_row)

        layout.addWidget(gp_dummy)

        layout.addStretch()
        return w

    # ─────────────────────────────────────────
    def _connect_signals(self):
        self._bridge.ctrl_msg.connect(lambda m: self._on_rx(m, "CTRL"))
        self._bridge.data_msg.connect(lambda m: self._on_rx(m, "DATA"))
        self._bridge.ctrl_cli.connect(lambda ok, addr:
            self._on_client("ctrl", ok, addr))
        self._bridge.data_cli.connect(lambda ok, addr:
            self._on_client("data", ok, addr))
        self._bridge.err_msg.connect(self._log_error)
        self._bridge.dummy_sent.connect(self._on_dummy_sent)

    # ─────────────────────────────────────────
    # 서버 제어
    # ─────────────────────────────────────────
    def _start_servers(self):
        port_c = self._spin_ctrl.value()
        port_d = self._spin_data.value()
        self._ctrl_srv = ServerWorker(
            "CTRL", port_c,
            on_message=self._bridge.ctrl_msg.emit,
            on_client=lambda ok, a: self._bridge.ctrl_cli.emit(ok, a),
            on_error=self._bridge.err_msg.emit,
        )
        self._data_srv = ServerWorker(
            "DATA", port_d,
            on_message=self._bridge.data_msg.emit,
            on_client=lambda ok, a: self._bridge.data_cli.emit(ok, a),
            on_error=self._bridge.err_msg.emit,
        )
        self._ctrl_srv.start()
        self._data_srv.start()
        self._log_system(f"서버 시작 CTRL:{port_c} DATA:{port_d}")

    def _restart_servers(self):
        if self._chk_ka.isChecked():
            self._chk_ka.setChecked(False)
        if self._ctrl_srv: self._ctrl_srv.stop()
        if self._data_srv: self._data_srv.stop()
        self._start_servers()

    # ─────────────────────────────────────────
    # 수신 처리
    # ─────────────────────────────────────────
    def _on_rx(self, msg: MesMessage, channel: str):
        self._rx += 1
        self._lbl_rx.setText(f"RX:{self._rx}")
        mid = msg.msg_id

        info = f"{len(msg.payload)}bytes"
        if mid == MsgId.VS99:
            info = "KeepAlive 응답"
        elif mid == MsgId.VS09:
            d = parse_vs09(msg.payload)
            commit = d.get("commit", "")
            suffix = d.get("suffix", "0")
            info = f"서열 요청 commit={commit} suffix={suffix}"
            if self._auto_respond and self._dummy_rows:
                self._auto_send_vs08(commit, suffix)
        elif mid == MsgId.VS02:
            line = msg.payload.rstrip(b"\x00 ").decode("ascii", errors="replace")
            info = f"서열 요청 line={line}"
        elif mid == MsgId.VS03:
            from app.mes.protocol import parse_vs03
            d = parse_vs03(msg.payload)
            info = (f"판단결과 body={d.get('body_number','')} "
                    f"{d.get('judgement','')} vcode={d.get('vision_code','')} "
                    f"ts={d.get('timestamp','')}")
        elif mid in (MsgId.VS15, MsgId.VS16):
            from app.mes.protocol import parse_vs15
            d = parse_vs15(msg.payload)
            info = (f"이미지 body={d.get('body_number','')} "
                    f"vcode={d.get('vision_code','')}/{d.get('item_code','')} "
                    f"{d.get('ok_ng','')} file={d.get('filename','')} "
                    f"size={d.get('image_size',0)}bytes")

        self._append_log(f"RX:{channel}", mid, info, "#58a6ff")

    def _on_client(self, channel: str, ok: bool, addr: str):
        lbl = self._lbl_ctrl if channel == "ctrl" else self._lbl_data
        port = self._spin_ctrl.value() if channel == "ctrl" else self._spin_data.value()
        tag = channel.upper()
        if ok:
            lbl.setText(f"● {tag}({port}): {addr}")
            lbl.setStyleSheet("color:#3fb950;font-weight:700;")
            self._log_system(f"[{tag}] 클라이언트 연결: {addr}")
        else:
            lbl.setText(f"● {tag}({port}): 대기")
            lbl.setStyleSheet("color:#f85149;font-weight:700;")
            self._log_system(f"[{tag}] 클라이언트 해제")

    # ─────────────────────────────────────────
    # 송신 버튼
    # ─────────────────────────────────────────
    def _toggle_keepalive(self, on: bool):
        if on:
            self._ka_timer.start(self._spin_ka.value())
            self._log_system(f"KA 자동 전송 시작 ({self._spin_ka.value()}ms)")
        else:
            self._ka_timer.stop()
            self._log_system("KA 자동 전송 중지")

    def _send_keepalive(self):
        pkt = _make_packet("VS98")
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", "VS98", "KeepAlive 요청", "#3fb950")

    def _send_vs01(self):
        alc = [c.strip() for c in self._e_alc.text().split(",") if c.strip()]
        payload = _make_vs01_payload(
            self._e_body.text(),
            self._e_opts.text(),
            self._e_ic.text(),
            self._e_ec.text(),
            alc,
            self._e_commit.text(),
        )
        pkt = _make_packet("VS01", payload)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", "VS01",
                             f"서열 바디={self._e_body.text().strip()} "
                             f"payload={len(payload)}bytes", "#3fb950")

    def _send_simple(self, msg_id: str, channel: str):
        pkt = _make_packet(msg_id)
        srv = self._ctrl_srv if channel == "ctrl" else self._data_srv
        if srv and srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log(f"TX:{channel.upper()}", msg_id,
                             "빈 패킷 전송", "#3fb950")

    def _send_vs06(self):
        fname = b"test.jpg"
        payload = fname + b"\x00" + struct.pack("<I", 123456)
        pkt = _make_packet("VS06", payload)
        if self._data_srv and self._data_srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:DATA", "VS06",
                             "이미지 응답 (test.jpg, 123456 bytes)", "#3fb950")

    # ─────────────────────────────────────────
    # 더미 CSV 관련
    # ─────────────────────────────────────────
    def _try_load_default_csv(self):
        default = _root / "data" / "dummy_sequence.csv"
        if default.exists():
            self._e_csv_path.setText(str(default))
            self._load_csv()

    def _browse_csv(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self, "더미 CSV 선택", str(_root / "data"), "CSV Files (*.csv)")
        if path:
            self._e_csv_path.setText(path)

    def _load_csv(self):
        raw = self._e_csv_path.text().strip()
        path = Path(raw) if raw else _root / "data" / "dummy_sequence.csv"
        if not path.exists():
            self._lbl_csv_stat.setText("파일 없음")
            self._lbl_csv_stat.setStyleSheet("color:#f85149;")
            self._log_error(f"CSV 없음: {path}")
            return
        try:
            rows, by_commit = load_dummy_csv(path)
            self._dummy_rows      = rows
            self._dummy_by_commit = by_commit
            self._dummy_index     = 0
            self._lbl_csv_stat.setText(f"{len(rows)}건 로드됨")
            self._lbl_csv_stat.setStyleSheet("color:#3fb950;")
            self._update_idx_label()
            self._log_system(f"더미 CSV 로드: {path.name}  {len(rows)}건")
        except Exception as e:
            self._lbl_csv_stat.setText("로드 실패")
            self._lbl_csv_stat.setStyleSheet("color:#f85149;")
            self._log_error(f"CSV 로드 오류: {e}")

    def _toggle_auto_respond(self, on: bool):
        self._auto_respond = on
        self._log_system(f"VS09 자동응답 {'활성화' if on else '비활성화'}")

    def _row_to_vs08_pkt(self, row: SequenceRow) -> bytes:
        payload = build_vs08_payload(
            body_number=row.body_number,
            commit=row.commit,
            options=row.options,
            int_color=row.int_color,
            ext_color=row.ext_color,
            p_codes=row.p_codes,
            q_codes=row.q_codes,
        )
        return _make_packet(MsgId.VS08, payload)

    def _auto_send_vs08(self, commit: str, suffix: str):
        """VS09 요청에 맞는 row를 CSV에서 찾아 VS08으로 응답."""
        if suffix == "1":
            # 다음 커밋 번호 계산
            try:
                next_c = f"{int(commit) + 1:04d}"
            except (ValueError, TypeError):
                next_c = commit
            row = self._dummy_by_commit.get(next_c)
        else:
            row = self._dummy_by_commit.get(commit)

        if row is None:
            # commit이 없으면 순차 인덱스 기반으로 전송
            if not self._dummy_rows:
                return
            row = self._dummy_rows[self._dummy_index % len(self._dummy_rows)]

        pkt = self._row_to_vs08_pkt(row)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", MsgId.VS08,
                             f"자동응답 body={row.body_number} commit={row.commit}",
                             "#d2a8ff")

    def _send_next_vs08(self):
        """순차 전송 버튼 — CSV에서 다음 행을 VS08로 전송."""
        if not self._dummy_rows:
            self._log_error("더미 CSV가 로드되지 않았습니다")
            return
        row = self._dummy_rows[self._dummy_index % len(self._dummy_rows)]
        pkt = self._row_to_vs08_pkt(row)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1
            self._lbl_tx.setText(f"TX:{self._tx}")
            self._bridge.dummy_sent.emit(
                self._dummy_index, row.body_number, row.commit)
            self._dummy_index += 1

    def _reset_dummy_index(self):
        self._dummy_index = 0
        self._update_idx_label()
        self._log_system("더미 인덱스 리셋")

    def _on_dummy_sent(self, idx: int, body: str, commit: str):
        self._update_idx_label()
        self._append_log("TX:CTRL", MsgId.VS08,
                         f"[{idx}] body={body} commit={commit}", "#d2a8ff")

    def _update_idx_label(self):
        total = len(self._dummy_rows)
        if total:
            cur = self._dummy_index % total
            self._lbl_idx.setText(f"인덱스: {cur + 1} / {total}")
        else:
            self._lbl_idx.setText("인덱스: -")

    # ─────────────────────────────────────────
    # 로그
    # ─────────────────────────────────────────
    def _append_log(self, direction: str, mid: str, info: str, color: str):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        html = (
            f'<span style="color:#555">[{ts}]</span> '
            f'<span style="color:{color};font-weight:700">'
            f'[{direction}][{mid}]</span> '
            f'<span style="color:#c9d1d9">{_esc(info)}</span>'
        )
        self._log.append(html)
        self._trim()

    def _log_system(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        html = (f'<span style="color:#555">[{ts}]</span> '
                f'<span style="color:#e3b341">[SYS] {_esc(text)}</span>')
        self._log.append(html)
        self._trim()

    def _log_error(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        html = (f'<span style="color:#555">[{ts}]</span> '
                f'<span style="color:#f85149">[ERR] {_esc(text)}</span>')
        self._log.append(html)
        self._trim()

    def _trim(self):
        doc = self._log.document()
        while doc.blockCount() > MAX_LOG_LINES:
            c = QTextCursor(doc)
            c.movePosition(QTextCursor.Start)
            c.select(QTextCursor.BlockUnderCursor)
            c.removeSelectedText()
            c.deleteChar()

    def closeEvent(self, event):
        self._ka_timer.stop()
        if self._ctrl_srv: self._ctrl_srv.stop()
        if self._data_srv: self._data_srv.stop()
        event.accept()


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;"))


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    app = QApplication(sys.argv)
    app.setApplicationName("SDOP 시뮬레이터")
    win = SimulatorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
