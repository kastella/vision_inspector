"""
run_simulator.py
SDOP 서버 시뮬레이터 — 완전 독립 실행형 (메인 앱과 무관)

실행:
    python run_simulator.py테

Windows 빌드 (PyInstaller):
    pip install pyinstaller PySide6
    pyinstaller --onefile --windowed --name SDOP_Simulator run_simulator.py
    → dist/SDOP_Simulator.exe
"""
from __future__ import annotations
import os
import sys
import csv
import socket
import signal
import struct
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLabel, QPushButton, QSplitter,
    QFormLayout, QLineEdit, QSpinBox, QCheckBox, QGroupBox, QTabWidget,
)
from PySide6.QtCore import Qt, Signal, QObject, QTimer
from PySide6.QtGui import QFont, QTextCursor

logger = logging.getLogger("sdop-sim")
MAX_LOG_LINES = 2000


# ══════════════════════════════════════════════════════════════
# 바이너리 프로토콜 (SDOP ↔ VISION)
# 메인 앱의 app/mes/protocol.py 와 동일 스펙을 여기에 자체 포함
# ══════════════════════════════════════════════════════════════
HEADER_FMT  = "<I4sIH8s"           # little-endian
HEADER_SIZE = struct.calcsize(HEADER_FMT)    # 22 bytes


@dataclass
class Header:
    length:    int
    msg_id:    str
    blk_size:  int
    blk_count: int
    spare:     bytes = field(default_factory=lambda: b"\x00" * 8)

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        length, id_b, blk_size, blk_count, spare = struct.unpack(
            HEADER_FMT, data[:HEADER_SIZE])
        return cls(length=length,
                   msg_id=id_b.rstrip(b"\x00").decode("ascii", errors="replace"),
                   blk_size=blk_size,
                   blk_count=blk_count,
                   spare=spare)

    def pack(self) -> bytes:
        id_b = self.msg_id.encode("ascii").ljust(4, b"\x00")[:4]
        return struct.pack(HEADER_FMT, self.length, id_b,
                           self.blk_size, self.blk_count, self.spare)


@dataclass
class MesMessage:
    header:  Header
    payload: bytes


def parse_header(data: bytes) -> Header | None:
    if len(data) < HEADER_SIZE:
        return None
    return Header.unpack(data)


def make_packet(msg_id: str, payload: bytes = b"") -> bytes:
    total = HEADER_SIZE + len(payload)
    hdr = Header(length=total, msg_id=msg_id,
                 blk_size=len(payload),
                 blk_count=1 if payload else 0)
    return hdr.pack() + payload


# VS08 고정 레이아웃: body(10)+opt(219)+int(3)+ext(3)+P(4000)+Q(1600) = 5835
VS08_PCODE_LEN = 4000
VS08_QCODE_LEN = 1600
VS08_CODE_UNIT = 4


def _pack_codes(codes: list[str], block_len: int, unit: int) -> bytes:
    buf = bytearray(b" " * block_len)
    slots = block_len // unit
    for i, code in enumerate(codes[:slots]):
        off = i * unit
        buf[off:off+unit] = code.encode("ascii").ljust(unit, b" ")[:unit]
    return bytes(buf)


def make_vs08_payload(body_number: str, commit: str, options: str,
                      int_color: str, ext_color: str,
                      p_codes: list[str], q_codes: list[str]) -> bytes:
    body = body_number.encode("ascii").ljust(10, b" ")[:10]
    cm   = commit.encode("ascii").ljust(4, b" ")[:4]
    opts = options.encode("ascii").ljust(219, b" ")[:219]
    ic   = int_color.encode("ascii").ljust(3, b" ")[:3]
    ec   = ext_color.encode("ascii").ljust(3, b" ")[:3]
    pb   = _pack_codes(p_codes, VS08_PCODE_LEN, VS08_CODE_UNIT)
    qb   = _pack_codes(q_codes, VS08_QCODE_LEN, VS08_CODE_UNIT)
    return body + cm + opts + ic + ec + pb + qb


# 메시지 ID
VS98 = "VS98"   # TX: KeepAlive 요청
VS99 = "VS99"   # RX: KeepAlive 응답
VS09 = "VS09"   # RX: 서열 요청
VS08 = "VS08"   # TX: 서열정보
VS17 = "VS17"   # TX: 이미지 전송 요청
VS03 = "VS03"   # RX: 판단결과
VS04 = "VS04"   # TX: 판단결과 응답
VS06 = "VS06"   # TX: 이미지 응답
VS15 = "VS15"   # RX: 판정 후 이미지 전송 (body 포함)
VS16 = "VS16"   # RX: 이미지 재전송


# ══════════════════════════════════════════════════════════════
# TCP 서버 워커
# ══════════════════════════════════════════════════════════════
class ServerWorker:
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

    def send(self, data: bytes) -> bool:
        with self._lock:
            if self._cli is None:
                self.on_error(f"[{self.name}] 클라이언트 미연결")
                return False
            try:
                self._cli.sendall(data)
                return True
            except Exception as e:
                self.on_error(f"[{self.name}] 전송 오류: {e}")
                self._cli = None
                return False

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


# ══════════════════════════════════════════════════════════════
# GUI
# ══════════════════════════════════════════════════════════════
class _Bridge(QObject):
    ctrl_msg = Signal(object)
    data_msg = Signal(object)
    ctrl_cli = Signal(bool, str)
    data_cli = Signal(bool, str)
    err_msg  = Signal(str)


class SimulatorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SDOP 서버 시뮬레이터 (Standalone)")
        self.resize(1200, 750)

        self._bridge = _Bridge()
        self._rx = 0
        self._tx = 0
        self._ka_timer = QTimer(self)
        self._ka_timer.timeout.connect(self._send_keepalive)

        self._dummy_rows: list[dict] = []
        self._dummy_by_commit: dict[str, dict] = {}
        self._dummy_index: int = 0
        self._auto_respond: bool = False

        self._build_ui()
        self._connect_signals()

        self._ctrl_srv: ServerWorker | None = None
        self._data_srv: ServerWorker | None = None
        self._start_servers()
        self._chk_ka.setChecked(True)       # 기본 자동 KA ON
        self._try_load_default_csv()

    # ─────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        sr = QHBoxLayout()
        self._lbl_ctrl = QLabel("● CTRL(6050): 대기")
        self._lbl_data = QLabel("● DATA(6051): 대기")
        self._lbl_rx   = QLabel("RX:0")
        self._lbl_tx   = QLabel("TX:0")
        for l in (self._lbl_ctrl, self._lbl_data):
            l.setStyleSheet("color:#f85149;font-weight:700;")
        sr.addWidget(self._lbl_ctrl); sr.addSpacing(12)
        sr.addWidget(self._lbl_data); sr.addSpacing(12)
        sr.addWidget(self._lbl_rx);   sr.addWidget(self._lbl_tx)
        sr.addStretch()
        root.addLayout(sr)

        split = QSplitter(Qt.Horizontal)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        font = QFont("Consolas", 9); font.setStyleHint(QFont.Monospace)
        self._log.setFont(font)
        self._log.setStyleSheet(
            "background:#0d1117;color:#c9d1d9;border:1px solid #30363d;")
        lw = QWidget(); lv = QVBoxLayout(lw); lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self._log)
        btn_clear = QPushButton("로그 지우기")
        btn_clear.clicked.connect(self._log.clear)
        lv.addWidget(btn_clear)
        split.addWidget(lw)

        split.addWidget(self._build_control_panel())
        split.setSizes([750, 450])
        root.addWidget(split, 1)

    def _build_control_panel(self) -> QWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_tab_sequence(), "서열/메시지")
        tabs.addTab(self._build_tab_keepalive(), "KeepAlive/포트")
        tabs.addTab(self._build_tab_dummy_csv(), "더미 CSV")
        return tabs

    def _build_tab_sequence(self) -> QWidget:
        w = QWidget(); layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)

        gp_vs01 = QGroupBox("VS08 서열정보 전송")
        vf = QFormLayout(gp_vs01)
        self._e_body   = QLineEdit("THW 911065")
        self._e_commit = QLineEdit("9827")
        self._e_opts   = QLineEdit("THLWH JU1   A3 2B DDS2A6")
        self._e_ic     = QLineEdit("WK ")
        self._e_ec     = QLineEdit("F1D")
        self._e_pcodes = QLineEdit("T32S,1GD0")
        self._e_qcodes = QLineEdit("A22A")
        vf.addRow("바디넘버(10):", self._e_body)
        vf.addRow("커밋(4):",      self._e_commit)
        vf.addRow("219옵션:",      self._e_opts)
        vf.addRow("내장컬러(3):",  self._e_ic)
        vf.addRow("외장컬러(3):",  self._e_ec)
        vf.addRow("P코드(쉼표):",  self._e_pcodes)
        vf.addRow("Q코드(쉼표):",  self._e_qcodes)
        btn_vs01 = QPushButton("VS08 전송"); btn_vs01.clicked.connect(self._send_vs08)
        vf.addRow("", btn_vs01)
        layout.addWidget(gp_vs01)

        # VS04 판단결과 응답 (body10+vcode3+ts14=27B, CTRL)
        gp_vs04 = QGroupBox("VS04 판단결과 응답 (CTRL)")
        f4 = QFormLayout(gp_vs04)
        self._e_v04_body  = QLineEdit("THW 911316")
        self._e_v04_vcode = QLineEdit("001")
        self._e_v04_ts    = QLineEdit("")
        self._e_v04_ts.setPlaceholderText("YYYYMMDDhhmmss (비우면 현재시각)")
        f4.addRow("바디(10):",     self._e_v04_body)
        f4.addRow("비전코드(3):",  self._e_v04_vcode)
        f4.addRow("타임스탬프(14):", self._e_v04_ts)
        btn_vs04 = QPushButton("VS04 전송"); btn_vs04.clicked.connect(self._send_vs04)
        f4.addRow("", btn_vs04)
        layout.addWidget(gp_vs04)

        # VS06 이미지 응답 (DATA)
        gp_vs06 = QGroupBox("VS06 이미지 응답 (DATA)")
        f6 = QFormLayout(gp_vs06)
        self._e_v06_fname = QLineEdit("test.jpg")
        self._e_v06_size  = QSpinBox(); self._e_v06_size.setRange(0, 100_000_000); self._e_v06_size.setValue(123456)
        f6.addRow("파일명:", self._e_v06_fname)
        f6.addRow("수신 바이트:", self._e_v06_size)
        btn_vs06 = QPushButton("VS06 전송"); btn_vs06.clicked.connect(self._send_vs06)
        f6.addRow("", btn_vs06)
        layout.addWidget(gp_vs06)

        # VS17 이미지 전송 요청 (CTRL, 빈 페이로드)
        gp_misc = QGroupBox("기타")
        mv = QVBoxLayout(gp_misc)
        btn_vs17 = QPushButton("VS17 이미지 전송 요청 (CTRL)")
        btn_vs17.clicked.connect(lambda: self._send_simple(VS17, "ctrl"))
        mv.addWidget(btn_vs17)
        layout.addWidget(gp_misc)

        layout.addStretch()
        return w

    def _build_tab_keepalive(self) -> QWidget:
        w = QWidget(); layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)

        gp_port = QGroupBox("포트 설정")
        pf = QFormLayout(gp_port)
        self._spin_ctrl = QSpinBox(); self._spin_ctrl.setRange(1, 65535); self._spin_ctrl.setValue(6050)
        self._spin_data = QSpinBox(); self._spin_data.setRange(1, 65535); self._spin_data.setValue(6051)
        btn_rebind = QPushButton("재시작"); btn_rebind.clicked.connect(self._restart_servers)
        pf.addRow("CTRL:", self._spin_ctrl)
        pf.addRow("DATA:", self._spin_data)
        pf.addRow("", btn_rebind)
        layout.addWidget(gp_port)

        gp_ka = QGroupBox("KeepAlive (VS98)")
        kv = QVBoxLayout(gp_ka)
        row = QHBoxLayout()
        self._chk_ka  = QCheckBox("자동 전송")
        self._spin_ka = QSpinBox(); self._spin_ka.setRange(100, 10000)
        self._spin_ka.setValue(1000); self._spin_ka.setSuffix(" ms")
        self._chk_ka.toggled.connect(self._toggle_keepalive)
        row.addWidget(self._chk_ka); row.addWidget(self._spin_ka)
        btn_ka = QPushButton("VS98 1회 전송"); btn_ka.clicked.connect(self._send_keepalive)
        kv.addLayout(row); kv.addWidget(btn_ka)
        layout.addWidget(gp_ka)

        # KeepAlive 전용 로그
        self._ka_log = QTextEdit(); self._ka_log.setReadOnly(True)
        font = QFont("Consolas", 9); font.setStyleHint(QFont.Monospace)
        self._ka_log.setFont(font)
        self._ka_log.setStyleSheet(
            "background:#0d1117;color:#c9d1d9;border:1px solid #30363d;")
        self._lbl_ka_count = QLabel("VS98/VS99 카운트: 0")
        self._lbl_ka_count.setStyleSheet("color:#8b949e;")
        self._ka_count = 0

        btn_ka_clear = QPushButton("KA 로그 지우기")
        btn_ka_clear.clicked.connect(self._ka_log.clear)

        layout.addWidget(self._lbl_ka_count)
        layout.addWidget(self._ka_log, 1)
        layout.addWidget(btn_ka_clear)
        return w

    def _build_tab_dummy_csv(self) -> QWidget:
        w = QWidget(); layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)

        gp_file = QGroupBox("CSV 파일")
        ff = QHBoxLayout(gp_file)
        self._e_csv_path = QLineEdit()
        self._e_csv_path.setPlaceholderText("data/dummy_sequence.csv")
        btn_load = QPushButton("불러오기")
        btn_load.clicked.connect(self._load_csv_from_ui)
        ff.addWidget(self._e_csv_path, 1)
        ff.addWidget(btn_load)
        layout.addWidget(gp_file)

        gp_auto = QGroupBox("자동 응답 (VS09 → VS08)")
        av = QVBoxLayout(gp_auto)
        self._chk_auto_respond = QCheckBox("VS09 수신시 자동으로 VS08 응답")
        self._chk_auto_respond.toggled.connect(self._on_auto_respond_toggled)
        self._lbl_dummy_status = QLabel("CSV 미로드")
        self._lbl_dummy_status.setStyleSheet("color:#8b949e;")
        av.addWidget(self._chk_auto_respond)
        av.addWidget(self._lbl_dummy_status)
        layout.addWidget(gp_auto)

        gp_manual = QGroupBox("수동 전송")
        mv = QVBoxLayout(gp_manual)
        row = QHBoxLayout()
        self._lbl_dummy_index = QLabel("인덱스: 0 / 0")
        btn_send_next = QPushButton("다음 행 VS08 전송")
        btn_reset = QPushButton("인덱스 리셋")
        btn_send_next.clicked.connect(self._send_next_vs08)
        btn_reset.clicked.connect(self._reset_dummy_index)
        row.addWidget(self._lbl_dummy_index)
        row.addWidget(btn_send_next)
        row.addWidget(btn_reset)
        mv.addLayout(row)
        layout.addWidget(gp_manual)

        layout.addStretch()
        return w

    def _connect_signals(self):
        self._bridge.ctrl_msg.connect(lambda m: self._on_rx(m, "CTRL"))
        self._bridge.data_msg.connect(lambda m: self._on_rx(m, "DATA"))
        self._bridge.ctrl_cli.connect(lambda ok, a: self._on_client("ctrl", ok, a))
        self._bridge.data_cli.connect(lambda ok, a: self._on_client("data", ok, a))
        self._bridge.err_msg.connect(self._log_error)

    # ─────────────────────────────────────────
    def _start_servers(self):
        port_c = self._spin_ctrl.value()
        port_d = self._spin_data.value()
        self._ctrl_srv = ServerWorker(
            "CTRL", port_c,
            on_message=self._bridge.ctrl_msg.emit,
            on_client=lambda ok, a: self._bridge.ctrl_cli.emit(ok, a),
            on_error=self._bridge.err_msg.emit)
        self._data_srv = ServerWorker(
            "DATA", port_d,
            on_message=self._bridge.data_msg.emit,
            on_client=lambda ok, a: self._bridge.data_cli.emit(ok, a),
            on_error=self._bridge.err_msg.emit)
        self._ctrl_srv.start(); self._data_srv.start()
        self._log_system(f"서버 시작 CTRL:{port_c} DATA:{port_d}")

    def _restart_servers(self):
        if self._chk_ka.isChecked():
            self._chk_ka.setChecked(False)
        if self._ctrl_srv: self._ctrl_srv.stop()
        if self._data_srv: self._data_srv.stop()
        self._start_servers()

    # ─────────────────────────────────────────
    def _on_rx(self, msg: MesMessage, channel: str):
        self._rx += 1
        self._lbl_rx.setText(f"RX:{self._rx}")
        mid = msg.header.msg_id

        info = f"{len(msg.payload)}bytes"
        if mid == VS99:
            info = "KeepAlive 응답"
        elif mid == VS09:
            cm  = msg.payload[:4].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
            sfx = msg.payload[4:5].decode("ascii", errors="replace") if len(msg.payload) >= 5 else ""
            tag = "현재" if sfx == "0" else ("다음" if sfx == "1" else f"?{sfx}")
            info = f"서열요청 commit={cm} ({tag})"
            if self._auto_respond:
                self._auto_send_vs08(cm, sfx)
        elif mid == VS03:
            p = msg.payload
            if len(p) >= 32:
                body = p[0:10].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                judg = p[10:15].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                vcod = p[15:18].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                ts   = p[18:32].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                info = f"판단결과 body={body} {judg} vcode={vcod} ts={ts}"
            else:
                info = f"판단결과 payload={len(p)}bytes (too short)"
        elif mid in (VS15, VS16):
            p = msg.payload
            if len(p) >= 122:
                fname = p[0:100].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                vcode = p[100:103].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                icode = p[103:105].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                okng  = p[105:107].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                body  = p[112:122].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
                img_n = len(p) - 122
                info = f"이미지 body={body} {vcode}/{icode} {okng} file={fname} img={img_n}bytes"
            else:
                info = f"{mid} payload={len(p)}bytes (too short)"

        self._append_log(f"RX:{channel}", mid, info, "#58a6ff")

    def _on_client(self, channel: str, ok: bool, addr: str):
        lbl  = self._lbl_ctrl if channel == "ctrl" else self._lbl_data
        port = self._spin_ctrl.value() if channel == "ctrl" else self._spin_data.value()
        tag  = channel.upper()
        if ok:
            lbl.setText(f"● {tag}({port}): {addr}")
            lbl.setStyleSheet("color:#3fb950;font-weight:700;")
            self._log_system(f"[{tag}] 클라이언트 연결: {addr}")
        else:
            lbl.setText(f"● {tag}({port}): 대기")
            lbl.setStyleSheet("color:#f85149;font-weight:700;")
            self._log_system(f"[{tag}] 클라이언트 해제")

    # ─────────────────────────────────────────
    def _toggle_keepalive(self, on: bool):
        if on:
            self._ka_timer.start(self._spin_ka.value())
            self._log_system(f"KA 자동 전송 시작 ({self._spin_ka.value()}ms)")
        else:
            self._ka_timer.stop()
            self._log_system("KA 자동 전송 중지")

    def _send_keepalive(self):
        pkt = make_packet(VS98)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", VS98, "KeepAlive 요청", "#3fb950")

    def _send_vs08(self):
        p_codes = [c.strip() for c in self._e_pcodes.text().split(",") if c.strip()]
        q_codes = [c.strip() for c in self._e_qcodes.text().split(",") if c.strip()]
        payload = make_vs08_payload(
            self._e_body.text(), self._e_commit.text(),
            self._e_opts.text(),
            self._e_ic.text(), self._e_ec.text(),
            p_codes, q_codes)
        pkt = make_packet(VS08, payload)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", VS08,
                             f"서열 바디={self._e_body.text().strip()} "
                             f"payload={len(payload)}bytes", "#3fb950")

    def _send_simple(self, msg_id: str, channel: str):
        pkt = make_packet(msg_id)
        srv = self._ctrl_srv if channel == "ctrl" else self._data_srv
        if srv and srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log(f"TX:{channel.upper()}", msg_id, "빈 패킷 전송", "#3fb950")

    def _send_vs04(self):
        body  = self._e_v04_body.text()
        vcode = self._e_v04_vcode.text()
        ts    = self._e_v04_ts.text().strip() or datetime.now().strftime("%Y%m%d%H%M%S")
        payload = (
            body.encode("ascii").ljust(10, b" ")[:10]
            + vcode.encode("ascii").ljust(3, b" ")[:3]
            + ts.encode("ascii").ljust(14, b" ")[:14]
        )
        pkt = make_packet(VS04, payload)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:CTRL", VS04,
                             f"판단응답 body={body.strip()} vcode={vcode.strip()} ts={ts}",
                             "#3fb950")

    def _send_vs06(self):
        fname = self._e_v06_fname.text()
        size  = self._e_v06_size.value()
        payload = fname.encode("ascii") + b"\x00" + struct.pack("<I", size)
        pkt = make_packet(VS06, payload)
        if self._data_srv and self._data_srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            self._append_log("TX:DATA", VS06,
                             f"이미지 응답 ({fname}, {size} bytes)", "#3fb950")

    # ─────────────────────────────────────────
    def _append_log(self, direction: str, mid: str, info: str, color: str):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        html = (f'<span style="color:#555">[{ts}]</span> '
                f'<span style="color:{color};font-weight:700">[{direction}][{mid}]</span> '
                f'<span style="color:#c9d1d9">{_esc(info)}</span>')
        # VS98/VS99 는 KeepAlive 탭 전용 로그로 분리
        if mid in (VS98, VS99):
            self._ka_log.append(html)
            self._ka_count += 1
            self._lbl_ka_count.setText(
                f"VS98/VS99 카운트: {self._ka_count}  (최근 {ts})")
            doc = self._ka_log.document()
            while doc.blockCount() > 2000:
                c = self._ka_log.textCursor()
                c.movePosition(c.Start); c.select(c.BlockUnderCursor)
                c.removeSelectedText(); c.deleteChar()
            return
        self._log.append(html); self._trim()

    def _log_system(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.append(f'<span style="color:#555">[{ts}]</span> '
                         f'<span style="color:#e3b341">[SYS] {_esc(text)}</span>')
        self._trim()

    def _log_error(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.append(f'<span style="color:#555">[{ts}]</span> '
                         f'<span style="color:#f85149">[ERR] {_esc(text)}</span>')
        self._trim()

    def _trim(self):
        doc = self._log.document()
        while doc.blockCount() > MAX_LOG_LINES:
            c = QTextCursor(doc); c.movePosition(QTextCursor.Start)
            c.select(QTextCursor.BlockUnderCursor)
            c.removeSelectedText(); c.deleteChar()

    # ─────────────────────────────────────────
    # 더미 CSV 관련
    # ─────────────────────────────────────────
    def _try_load_default_csv(self) -> None:
        default = Path(__file__).resolve().parent / "data" / "dummy_sequence.csv"
        if default.exists():
            self._e_csv_path.setText(str(default))
            self._load_csv(str(default))

    def _load_csv_from_ui(self) -> None:
        path = self._e_csv_path.text().strip() or "data/dummy_sequence.csv"
        self._load_csv(path)

    def _load_csv(self, path: str) -> None:
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parent / p
        try:
            rows: list[dict] = []
            by_commit: dict[str, dict] = {}
            with open(p, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    rows.append(row)
                    by_commit[row["commit"].strip()] = row
            self._dummy_rows = rows
            self._dummy_by_commit = by_commit
            self._dummy_index = 0
            self._lbl_dummy_status.setText(f"로드 완료: {len(rows)}건  ({p.name})")
            self._lbl_dummy_index.setText(f"인덱스: 0 / {len(rows)}")
            self._log_system(f"더미 CSV 로드: {p}  ({len(rows)}건)")
        except Exception as e:
            self._log_error(f"CSV 로드 실패: {e}")

    def _on_auto_respond_toggled(self, on: bool) -> None:
        self._auto_respond = on
        state = "ON" if on else "OFF"
        self._log_system(f"VS09 자동응답 {state}")

    def _auto_send_vs08(self, commit: str, suffix: str) -> None:
        if not self._dummy_rows:
            self._log_error("더미 CSV 미로드 — VS08 자동응답 불가")
            return
        if suffix == "1":
            try:
                next_commit = f"{int(commit) + 1:04d}"
            except ValueError:
                next_commit = commit
            row = self._dummy_by_commit.get(next_commit)
            if row is None:
                idx = (self._dummy_index + 1) % len(self._dummy_rows)
                row = self._dummy_rows[idx]
        else:
            row = self._dummy_by_commit.get(commit)
            if row is None:
                row = self._dummy_rows[self._dummy_index % len(self._dummy_rows)]

        self._send_vs08_row(row, auto=True)

    def _send_vs08_row(self, row: dict, auto: bool = False) -> None:
        p_codes = [c.strip() for c in row.get("p_codes", "").split("|") if c.strip()]
        q_codes = [c.strip() for c in row.get("q_codes", "").split("|") if c.strip()]
        payload = make_vs08_payload(
            row["body_number"], row["commit"],
            row.get("options", ""),
            row.get("int_color", ""), row.get("ext_color", ""),
            p_codes, q_codes)
        pkt = make_packet(VS08, payload)
        if self._ctrl_srv and self._ctrl_srv.send(pkt):
            self._tx += 1; self._lbl_tx.setText(f"TX:{self._tx}")
            prefix = "자동응답" if auto else "수동"
            self._append_log("TX:CTRL", VS08,
                             f"{prefix} body={row['body_number'].strip()} "
                             f"commit={row['commit'].strip()} "
                             f"payload={len(payload)}bytes", "#3fb950")

    def _send_next_vs08(self) -> None:
        if not self._dummy_rows:
            self._log_error("더미 CSV 미로드")
            return
        row = self._dummy_rows[self._dummy_index % len(self._dummy_rows)]
        self._send_vs08_row(row, auto=False)
        self._dummy_index = (self._dummy_index + 1) % len(self._dummy_rows)
        self._lbl_dummy_index.setText(
            f"인덱스: {self._dummy_index} / {len(self._dummy_rows)}")

    def _reset_dummy_index(self) -> None:
        self._dummy_index = 0
        self._lbl_dummy_index.setText(f"인덱스: 0 / {len(self._dummy_rows)}")
        self._log_system("더미 인덱스 리셋")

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
        datefmt="%H:%M:%S")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    app = QApplication(sys.argv)
    app.setApplicationName("SDOP Simulator")
    win = SimulatorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
