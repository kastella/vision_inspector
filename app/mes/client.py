"""
app/mes/client.py
SDOP TCP 클라이언트 — 바이너리 프로토콜
PORT 6050(제어) / PORT 6051(데이터) 두 연결 관리
"""
from __future__ import annotations
import logging
import socket
import threading
from typing import Callable

from app.mes.protocol import HEADER_SIZE, parse_header, MesMessage

logger = logging.getLogger(__name__)


class MesTcpClient:
    """
    단일 TCP 연결 워커. 22바이트 헤더 기반 바이너리 프로토콜 수신.
    on_message(msg: MesMessage)     완전한 메시지 수신
    on_status(connected: bool)      연결 상태 변경
    on_error(msg: str)              오류 → UI 표시용
    """

    def __init__(self, name: str, host: str, port: int,
                 reconnect_ms: int = 3000,
                 on_message: Callable[["MesMessage"], None] | None = None,
                 on_status:  Callable[[bool], None] | None = None,
                 on_error:   Callable[[str], None] | None = None):
        self.name         = name
        self.host         = host
        self.port         = port
        self.reconnect_ms = reconnect_ms
        self.on_message   = on_message
        self.on_status    = on_status
        self.on_error     = on_error

        self._sock: socket.socket | None = None
        self._lock      = threading.Lock()
        self._stop      = threading.Event()
        self._connected = False
        self._thread    = threading.Thread(target=self._run, daemon=True,
                                           name=f"mes-{name}")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._disconnect()
        self._thread.join(timeout=4.0)

    def send(self, data: bytes):
        with self._lock:
            if self._sock is None:
                self._emit_error(f"[{self.name}] 미연결 — 전송 건너뜀")
                return
            try:
                self._sock.sendall(data)
                logger.debug(f"[{self.name}] TX {len(data)}bytes")
            except Exception as e:
                self._emit_error(f"[{self.name}] 전송 오류: {e}")
                self._disconnect()

    @property
    def connected(self) -> bool:
        return self._connected

    # ─────────────────────────────────────────
    def _run(self):
        while not self._stop.is_set():
            if self._connect():
                self._recv_loop()
            if not self._stop.is_set():
                self._emit_error(
                    f"[{self.name}] 재연결 대기 {self.reconnect_ms}ms...")
                self._stop.wait(self.reconnect_ms / 1000.0)

    def _connect(self) -> bool:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=5.0)
            sock.settimeout(1.0)
            with self._lock:
                self._sock = sock
            self._connected = True
            logger.info(f"[{self.name}] 연결: {self.host}:{self.port}")
            if self.on_status:
                self.on_status(True)
            return True
        except Exception as e:
            self._emit_error(
                f"[{self.name}] 연결 실패 ({self.host}:{self.port}): {e}")
            return False

    def _recv_loop(self):
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self._sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                # 헤더가 쌓일 때까지 대기
                while len(buf) >= HEADER_SIZE:
                    hdr = parse_header(buf)
                    if hdr is None:
                        break
                    total = hdr.length
                    if len(buf) < total:
                        break   # 전체 패킷 미도착
                    payload = buf[HEADER_SIZE:total]
                    buf = buf[total:]
                    msg = MesMessage(header=hdr, payload=payload)
                    if self.on_message:
                        self.on_message(msg)
            except socket.timeout:
                continue
            except Exception as e:
                self._emit_error(f"[{self.name}] 수신 오류: {e}")
                break
        self._disconnect()

    def _disconnect(self):
        with self._lock:
            if self._sock:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
        if self._connected:
            self._connected = False
            logger.info(f"[{self.name}] 연결 끊김")
            if self.on_status:
                self.on_status(False)

    def _emit_error(self, msg: str):
        if self.on_error:
            self.on_error(msg)


class MesClient:
    """PORT 6050(제어) + PORT 6051(데이터) 두 연결 통합 관리."""

    def __init__(self, host: str,
                 port_control: int, port_data: int,
                 reconnect_ms: int = 3000,
                 on_ctrl_msg: Callable[["MesMessage"], None] | None = None,
                 on_data_msg: Callable[["MesMessage"], None] | None = None,
                 on_status:   Callable[[str, bool], None] | None = None,
                 on_error:    Callable[[str], None] | None = None):

        self._ctrl = MesTcpClient(
            name="CTRL", host=host, port=port_control,
            reconnect_ms=reconnect_ms,
            on_message=on_ctrl_msg,
            on_status=lambda ok: on_status and on_status("control", ok),
            on_error=on_error,
        )
        self._data = MesTcpClient(
            name="DATA", host=host, port=port_data,
            reconnect_ms=reconnect_ms,
            on_message=on_data_msg,
            on_status=lambda ok: on_status and on_status("data", ok),
            on_error=on_error,
        )

    def start(self):
        self._ctrl.start()
        self._data.start()

    def stop(self):
        self._ctrl.stop()
        self._data.stop()

    def send_control(self, data: bytes):
        self._ctrl.send(data)

    def send_data(self, data: bytes):
        self._data.send(data)

    @property
    def ctrl_connected(self) -> bool:
        return self._ctrl.connected

    @property
    def data_connected(self) -> bool:
        return self._data.connected
