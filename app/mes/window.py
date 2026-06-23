"""
app/mes/window.py
SDOP 통신 전용 독립 창 — 별도 프로세스에서 실행
바이너리 프로토콜 (22바이트 헤더 + 데이터)
"""
from __future__ import annotations
import logging
from datetime import datetime

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLabel, QPushButton, QFrame, QSplitter,
    QFormLayout, QLineEdit, QSpinBox, QCheckBox, QTabWidget,
)
from PySide6.QtCore import Qt, Signal, QObject, QTimer
from PySide6.QtGui import QFont, QTextCursor

from app.core.config import MesConfig
from app.mes.protocol import (
    MesMessage, MsgId,
    build_vs99, build_vs09, build_vs03, build_vs15, build_vs16,
    parse_vs08, parse_vs06, parse_vs04,
)
from app.mes.client import MesClient
from app.mes.ipc import IpcPusher, IpcPuller
from app.mes.sequence_manager import SequenceManager, next_commit

logger = logging.getLogger(__name__)
MAX_LOG_LINES = 2000


def _pid_alive(pid: int) -> bool:
    """크로스 플랫폼 프로세스 생존 확인."""
    if not pid or pid <= 0:
        return False
    import os, sys
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if not ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


class _Bridge(QObject):
    ctrl_msg   = Signal(object)         # MesMessage (6050 수신)
    data_msg   = Signal(object)         # MesMessage (6051 수신)
    tx_log     = Signal(str, str)       # (msg_id, info) 송신 로그
    status_chg = Signal(str, bool)      # ("control"|"data", connected)
    error_msg  = Signal(str)
    ipc_in     = Signal(dict)


class MesWindow(QMainWindow):
    def __init__(self, config: MesConfig, parent=None, watchdog: dict | None = None):
        super().__init__(parent)
        self.config = config
        self._bridge = _Bridge()
        self._rx_count = 0
        self._tx_count = 0
        self._watchdog = watchdog or {}
        self._wd_missing_since: float | None = None
        self._wd_restarting = False

        self.setWindowTitle("SDOP 통신 모니터")
        self.resize(1100, 700)
        self._build_ui()
        self._connect_signals()
        self._start_client()

        self._ipc_push = IpcPusher(config.ipc_push_port)
        self._ipc_pull = IpcPuller(config.ipc_pull_port,
                                   callback=self._bridge.ipc_in.emit)
        self._ipc_pull.start()

        # 서열 매니저
        self._seq = SequenceManager(
            csv_dir=config.csv_dir,
            queue_forward=config.queue_forward,
            queue_backward=config.queue_backward,
            retention_count=config.retention_count,
            retention_days=config.retention_days,
            poll_interval_ms=config.poll_interval_ms,
            request_cb=self._send_vs09,
        )
        self._seq.start_polling()
        self._log_system(f"서열 매니저 시작 → {self._seq.csv_path}")

        # 메인 프로세스 감시 타이머 — 죽으면 3초 내 재실행
        if self._watchdog.get("parent_pid"):
            self._wd_timer = QTimer(self)
            self._wd_timer.setInterval(1000)
            self._wd_timer.timeout.connect(self._check_parent_alive)
            self._wd_timer.start()
            self._log_system(
                f"메인 감시 시작 (PID={self._watchdog['parent_pid']}, "
                f"timeout={self._watchdog.get('timeout_s', 3.0)}s)")

    def _check_parent_alive(self):
        import os, time, subprocess
        pid = self._watchdog.get("parent_pid")
        if not pid or self._wd_restarting:
            return
        alive = _pid_alive(pid)
        if alive:
            self._wd_missing_since = None
            return
        now = time.monotonic()
        if self._wd_missing_since is None:
            self._wd_missing_since = now
            self._log_error(f"메인(PID={pid}) 응답 없음 — 감시 시작")
            return
        if now - self._wd_missing_since < self._watchdog.get("timeout_s", 3.0):
            return
        # 재실행
        self._wd_restarting = True
        python = self._watchdog.get("python") or ""
        argv = list(self._watchdog.get("argv") or [])
        cwd = self._watchdog.get("cwd") or None
        if not python or not argv:
            self._log_error("메인 재실행 정보 없음 — 스킵")
            self._wd_restarting = False
            return
        cmd = [python, *argv]
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, close_fds=True)
            self._watchdog["parent_pid"] = proc.pid
            self._wd_missing_since = None
            self._log_system(f"메인 재실행 완료 → PID={proc.pid}")
        except Exception as e:
            self._log_error(f"메인 재실행 실패: {e}")
        finally:
            self._wd_restarting = False

    def _start_client(self):
        self._client = MesClient(
            host=self.config.host,
            port_control=self.config.port_control,
            port_data=self.config.port_data,
            reconnect_ms=self.config.reconnect_interval_ms,
            on_ctrl_msg=self._bridge.ctrl_msg.emit,
            on_data_msg=self._bridge.data_msg.emit,
            on_status=self._bridge.status_chg.emit,
            on_error=self._bridge.error_msg.emit,
        )
        if self.config.enabled:
            self._client.start()
            self._log_system("SDOP 클라이언트 시작...")

    # ─────────────────────────────────────────
    # UI 구성
    # ─────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        status_row = QHBoxLayout()
        self._lbl_ctrl = QLabel("● CTRL(6050): 미연결")
        self._lbl_ctrl.setStyleSheet("color:#f85149;font-weight:700;")
        self._lbl_data = QLabel("● DATA(6051): 미연결")
        self._lbl_data.setStyleSheet("color:#f85149;font-weight:700;")
        self._lbl_rx = QLabel("RX:0")
        self._lbl_tx = QLabel("TX:0")
        self._lbl_body = QLabel("바디: —")
        self._lbl_body.setStyleSheet("color:#e3b341;font-weight:600;")

        btn_reconnect = QPushButton("재연결")
        btn_reconnect.setFixedWidth(70)
        btn_reconnect.clicked.connect(self._reconnect)

        status_row.addWidget(self._lbl_ctrl)
        status_row.addSpacing(12)
        status_row.addWidget(self._lbl_data)
        status_row.addSpacing(12)
        status_row.addWidget(self._lbl_body)
        status_row.addSpacing(12)
        status_row.addWidget(self._lbl_rx)
        status_row.addWidget(self._lbl_tx)
        status_row.addStretch()
        status_row.addWidget(btn_reconnect)
        root.addLayout(status_row)

        splitter = QSplitter(Qt.Horizontal)

        font = QFont("Menlo, Monaco, Courier New", 9)
        font.setStyleHint(QFont.Monospace)
        log_style = "background:#0d1117;color:#c9d1d9;border:1px solid #30363d;"

        # 메인 통신 로그
        self._log_edit = QTextEdit()
        self._log_edit.setReadOnly(True)
        self._log_edit.setFont(font)
        self._log_edit.setStyleSheet(log_style)

        # KeepAlive 전용 로그 (VS98/VS99 분리)
        self._ka_edit = QTextEdit()
        self._ka_edit.setReadOnly(True)
        self._ka_edit.setFont(font)
        self._ka_edit.setStyleSheet(log_style)
        self._ka_count = 0
        self._lbl_ka = QLabel("KeepAlive RX/TX: 0")
        self._lbl_ka.setStyleSheet("color:#8b949e;")

        tabs = QTabWidget()

        # 탭1: 통신 로그
        log_w = QWidget()
        lv = QVBoxLayout(log_w)
        lv.setContentsMargins(4, 4, 4, 4)
        lv.addWidget(self._log_edit)
        btn_clear = QPushButton("로그 지우기")
        btn_clear.clicked.connect(self._log_edit.clear)
        lv.addWidget(btn_clear)
        tabs.addTab(log_w, "통신 로그")

        # 탭2: KeepAlive
        ka_w = QWidget()
        kv = QVBoxLayout(ka_w)
        kv.setContentsMargins(4, 4, 4, 4)
        kv.addWidget(self._lbl_ka)
        kv.addWidget(self._ka_edit)
        btn_ka_clear = QPushButton("KeepAlive 로그 지우기")
        btn_ka_clear.clicked.connect(self._ka_edit.clear)
        kv.addWidget(btn_ka_clear)
        tabs.addTab(ka_w, "KeepAlive")

        splitter.addWidget(tabs)
        splitter.addWidget(self._build_config_panel())
        splitter.setSizes([800, 300])
        root.addWidget(splitter, 1)

    def _build_config_panel(self) -> QWidget:
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)

        lbl = QLabel("SDOP 연결 설정")
        lbl.setStyleSheet("font-weight:700;font-size:13px;")
        layout.addWidget(lbl)

        form = QFormLayout()
        self._edit_host = QLineEdit(self.config.host)
        self._spin_ctrl = QSpinBox()
        self._spin_ctrl.setRange(1, 65535)
        self._spin_ctrl.setValue(self.config.port_control)
        self._spin_data = QSpinBox()
        self._spin_data.setRange(1, 65535)
        self._spin_data.setValue(self.config.port_data)
        self._edit_line = QLineEdit(self.config.line_id)
        self._chk_enabled = QCheckBox("활성화")
        self._chk_enabled.setChecked(self.config.enabled)

        form.addRow("호스트:", self._edit_host)
        form.addRow("PORT 제어:", self._spin_ctrl)
        form.addRow("PORT 데이터:", self._spin_data)
        form.addRow("라인 ID:", self._edit_line)
        form.addRow("", self._chk_enabled)
        layout.addLayout(form)

        btn_save = QPushButton("설정 저장 & 재연결")
        btn_save.clicked.connect(self._save_and_reconnect)
        layout.addWidget(btn_save)
        layout.addStretch()
        return panel

    # ─────────────────────────────────────────
    # 시그널 연결
    # ─────────────────────────────────────────
    def _connect_signals(self):
        self._bridge.ctrl_msg.connect(self._on_ctrl_msg)
        self._bridge.data_msg.connect(self._on_data_msg)
        self._bridge.tx_log.connect(
            lambda mid, info: self._append_log("TX", mid, info, "#3fb950"))
        self._bridge.status_chg.connect(self._on_status)
        self._bridge.error_msg.connect(self._log_error)
        self._bridge.ipc_in.connect(self._on_ipc_in)

    # ─────────────────────────────────────────
    # 메시지 처리
    # ─────────────────────────────────────────
    def _on_ctrl_msg(self, msg: MesMessage):
        self._rx_count += 1
        self._lbl_rx.setText(f"RX:{self._rx_count}")

        if msg.msg_id == MsgId.VS98:
            resp = build_vs99()
            self._client.send_control(resp)
            self._tx_count += 1
            self._lbl_tx.setText(f"TX:{self._tx_count}")
            self._bridge.tx_log.emit("VS99", "KeepAlive 응답")
            self._append_log("RX", "VS98", "KeepAlive 요청", "#58a6ff")

        elif msg.msg_id == MsgId.VS08:
            info   = parse_vs08(msg.payload)
            body   = info.get("body_number", "?")
            commit = info.get("commit", "")
            self._lbl_body.setText(f"바디: {body} (커밋 {commit})")
            self._append_log("RX", "VS08",
                             f"바디={body} 커밋={commit} "
                             f"내장={info.get('int_color','')} "
                             f"외장={info.get('ext_color','')} "
                             f"P={len(info.get('p_codes',[]))} "
                             f"Q={len(info.get('q_codes',[]))}",
                             "#58a6ff")
            # 서열 매니저에 저장 + 앞으로 당기기 anchor 이동
            row = self._seq.save(info)
            if row.commit:
                self._seq.set_pull_anchor(row.commit)
            self._ipc_push.send({"type": "VS08", **info})

        elif msg.msg_id == MsgId.VS04:
            info = parse_vs04(msg.payload)
            self._append_log("RX", "VS04",
                             f"판단결과응답 body={info.get('body_number','')} "
                             f"vcode={info.get('vision_code','')} "
                             f"ts={info.get('timestamp','')}",
                             "#58a6ff")
            self._ipc_push.send({"type": "VS04", **info})

        elif msg.msg_id == MsgId.VS17:
            self._append_log("RX", "VS17", "이미지 전송 요청", "#58a6ff")
            self._ipc_push.send({"type": "VS17",
                                 "payload_hex": msg.payload.hex()})

    def _on_data_msg(self, msg: MesMessage):
        self._rx_count += 1
        self._lbl_rx.setText(f"RX:{self._rx_count}")

        if msg.msg_id == MsgId.VS06:
            info = parse_vs06(msg.payload)
            self._append_log("RX", "VS06",
                             f"파일={info.get('filename','')}  "
                             f"패킷={info.get('packet_size',0)}bytes",
                             "#79c0ff")
            self._ipc_push.send({"type": "VS06", **info})

    def _on_status(self, channel: str, connected: bool):
        ok_style = "color:#3fb950;font-weight:700;"
        ng_style = "color:#f85149;font-weight:700;"
        if channel == "control":
            port = self.config.port_control
            self._lbl_ctrl.setText(
                f"● CTRL({port}): {'연결됨' if connected else '미연결'}")
            self._lbl_ctrl.setStyleSheet(ok_style if connected else ng_style)
            if connected:
                self._log_system("[CTRL] 연결됨 — 서열 폴링은 요청 트리거에서 수행")
        else:
            port = self.config.port_data
            self._lbl_data.setText(
                f"● DATA({port}): {'연결됨' if connected else '미연결'}")
            self._lbl_data.setStyleSheet(ok_style if connected else ng_style)

        self._log_system(
            f"[{channel.upper()}] {'연결됨' if connected else '연결 끊김'}")
        self._ipc_push.send({"type": "STATUS", "channel": channel,
                             "connected": connected})

    def _on_ipc_in(self, data: dict):
        """메인프로세스 → MES창: 결과/이미지 전송 요청."""
        t = data.get("type", "")
        if t == "SEND_VS03":
            raw = build_vs03(
                body_number = data.get("body_number", ""),
                judgement   = data.get("judgement", "NG"),
                vision_code = data.get("vision_code", ""),
                timestamp   = data.get("timestamp", ""),
            )
            # VS03는 제어 포트(6050)로 전송
            self._client.send_control(raw)
            self._tx_count += 1
            self._lbl_tx.setText(f"TX:{self._tx_count}")
            self._bridge.tx_log.emit(
                "VS03", f"{data.get('body_number','')} {data.get('judgement','')} "
                        f"vcode={data.get('vision_code','')}")

        elif t in ("SEND_VS15", "SEND_VS16"):
            builder = build_vs15 if t == "SEND_VS15" else build_vs16
            raw = builder(
                filename    = data.get("filename", ""),
                vision_code = data.get("vision_code", ""),
                item_code   = data.get("item_code", ""),
                ok_ng       = data.get("ok_ng", "NG"),
                body_number = data.get("body_number", ""),
                image_data  = bytes.fromhex(data.get("data_hex", "")),
                spare       = data.get("spare", ""),
            )
            self._client.send_data(raw)
            self._tx_count += 1
            self._lbl_tx.setText(f"TX:{self._tx_count}")
            self._bridge.tx_log.emit(
                t[5:], f"{data.get('body_number','')} {data.get('vision_code','')}/"
                       f"{data.get('item_code','')} {data.get('ok_ng','')} "
                       f"{data.get('filename','')}")

        elif t == "VS09_REQ":
            # 메인 → MES: 특정 커밋 요청 (suffix 0=현재, 1=다음)
            commit = data.get("commit", "")
            suffix = data.get("suffix", "0")
            if commit:
                self._send_vs09(commit, suffix)
                if suffix == "0" and commit not in self._seq._by_commit:
                    self._seq.set_pull_anchor(commit)

        elif t == "SEQ_LOOKUP":
            # 메인 → MES: CSV 조회 요청 (body 또는 commit)
            body   = data.get("body_number", "")
            commit = data.get("commit", "")
            row = None
            if body:
                row = self._seq.lookup_by_body(body)
            elif commit:
                row = self._seq.lookup_by_commit(commit)
            self._ipc_push.send({
                "type": "SEQ_LOOKUP_RESULT",
                "query": {"body_number": body, "commit": commit},
                "found": row is not None,
                "row":   (row and row.to_csv_dict()) or {},
            })

        elif t == "SEQ_MARK_INSPECTED":
            self._seq.mark_inspected(
                data.get("commit", ""), data.get("status", ""))

        elif t == "SHOW_MES_WINDOW":
            self.showNormal()
            self.raise_()
            self.activateWindow()
            return

        elif t == "HIDE_MES_WINDOW":
            self.hide()
            return

        elif t == "SEQ_RESET":
            # 검사중지 — 메모리 상태 초기화
            self._seq.reset_inspection_state()
            self._log_system("서열 상태 초기화 (검사중지)")

    def _send_vs09(self, commit: str, suffix: str = "0"):
        """VS09 요청 전송 + 로그. sequence_manager.request_cb 로도 사용."""
        if not self._client or not self._client.ctrl_connected:
            return
        req = build_vs09(commit, suffix)
        self._client.send_control(req)
        self._tx_count += 1
        self._lbl_tx.setText(f"TX:{self._tx_count}")
        tag = "현재" if suffix == "0" else "다음"
        self._bridge.tx_log.emit("VS09", f"{tag} 차량 요청 commit={commit}")

    # ─────────────────────────────────────────
    # 로그
    # ─────────────────────────────────────────
    def _append_log(self, direction: str, msg_id: str,
                    info: str, color: str):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        html = (
            f'<span style="color:#555">[{ts}]</span> '
            f'<span style="color:{color};font-weight:700">'
            f'[{direction}][{msg_id}]</span> '
            f'<span style="color:#c9d1d9">{_esc(info)}</span>'
        )
        # VS98/VS99 는 KeepAlive 탭으로 분리
        if msg_id in ("VS98", "VS99"):
            self._ka_edit.append(html)
            self._ka_count += 1
            self._lbl_ka.setText(f"KeepAlive RX/TX: {self._ka_count}  "
                                 f"(최근: {ts})")
            self._trim_ka_log()
            return
        self._log_edit.append(html)
        self._trim_log()

    def _trim_ka_log(self):
        doc = self._ka_edit.document()
        while doc.blockCount() > MAX_LOG_LINES:
            cursor = QTextCursor(doc)
            cursor.movePosition(QTextCursor.Start)
            cursor.select(QTextCursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()

    def _log_system(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        html = (f'<span style="color:#555">[{ts}]</span> '
                f'<span style="color:#e3b341">[SYS] {_esc(text)}</span>')
        self._log_edit.append(html)
        self._trim_log()

    def _log_error(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        html = (f'<span style="color:#555">[{ts}]</span> '
                f'<span style="color:#f85149">[ERR] {_esc(text)}</span>')
        self._log_edit.append(html)
        self._trim_log()

    def _trim_log(self):
        doc = self._log_edit.document()
        while doc.blockCount() > MAX_LOG_LINES:
            cursor = QTextCursor(doc)
            cursor.movePosition(QTextCursor.Start)
            cursor.select(QTextCursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()

    # ─────────────────────────────────────────
    # 재연결 / 설정 저장
    # ─────────────────────────────────────────
    def _reconnect(self):
        self._client.stop()
        self._start_client()
        self._log_system("재연결 시도...")

    def _save_and_reconnect(self):
        self.config.host         = self._edit_host.text().strip()
        self.config.port_control = self._spin_ctrl.value()
        self.config.port_data    = self._spin_data.value()
        self.config.line_id      = self._edit_line.text().strip()
        self.config.enabled      = self._chk_enabled.isChecked()

        from app.core.config import AppConfig
        cfg = AppConfig.load()
        cfg.mes = self.config
        cfg.save()
        self._log_system("설정 저장 완료")
        self._reconnect()

    def closeEvent(self, event):
        # 창을 닫아도 프로세스는 백그라운드 유지 — 숨기기만
        event.ignore()
        self.hide()


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;"))
