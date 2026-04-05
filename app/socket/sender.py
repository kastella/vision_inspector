"""
app/socket/sender.py
ZeroMQ 기반 검사 결과 소켓 송신
"""
from __future__ import annotations
import json
import logging
import threading
from app.core.inspection_result import InspectionFrame
from app.core.config import SocketConfig

logger = logging.getLogger(__name__)


class SocketSender:
    def __init__(self, config: SocketConfig):
        self.config = config
        self._socket = None
        self._ctx = None
        self._lock = threading.Lock()
        if config.enabled:
            self._connect()

    def _connect(self):
        try:
            import zmq
            self._ctx = zmq.Context()
            self._socket = self._ctx.socket(zmq.PUB)
            addr = (f"{self.config.protocol}://"
                    f"{self.config.host}:{self.config.port}")
            self._socket.bind(addr)
            logger.info(f"소켓 바인드: {addr}")
        except Exception as e:
            logger.error(f"소켓 연결 실패: {e}")

    def send(self, frame: InspectionFrame):
        if not self.config.enabled or self._socket is None:
            return
        with self._lock:
            try:
                payload = json.dumps(
                    frame.to_dict(), ensure_ascii=False
                ).encode("utf-8")
                self._socket.send(payload, flags=1)  # NOBLOCK
            except Exception as e:
                logger.error(f"소켓 송신 오류: {e}")

    def close(self):
        if self._socket:
            self._socket.close()
        if self._ctx:
            self._ctx.term()
