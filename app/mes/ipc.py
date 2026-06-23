"""
app/mes/ipc.py
ZMQ PUSH/PULL IPC — MES프로세스 ↔ 메인프로세스 간 통신
"""
from __future__ import annotations
import logging
import os
import signal
import subprocess
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)


def _release_port(port: int) -> None:
    """포트를 점유 중인 프로세스를 종료한다 (이전 비정상 종료 잔여 소켓 처리)."""
    try:
        r = subprocess.run(
            ["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True, text=True, timeout=2,
        )
        for pid_str in r.stdout.strip().splitlines():
            try:
                os.kill(int(pid_str), signal.SIGTERM)
                logger.warning(f"포트 {port} 점유 프로세스 종료: PID {pid_str}")
            except ProcessLookupError:
                pass
        time.sleep(0.3)
    except Exception as e:
        logger.debug(f"포트 해제 시도 실패: {e}")


class IpcPusher:
    """메시지를 상대 프로세스로 밀어넣는 쪽."""

    def __init__(self, port: int):
        import zmq
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.LINGER, 0)  # close() 즉시 포트 해제
        try:
            self._sock.bind(f"tcp://127.0.0.1:{port}")
        except zmq.ZMQError:
            _release_port(port)
            self._sock.bind(f"tcp://127.0.0.1:{port}")
        self._lock = threading.Lock()
        logger.info(f"IPC PUSH 바인드: {port}")

    def send(self, payload: dict):
        with self._lock:
            try:
                self._sock.send_json(payload, flags=1)  # NOBLOCK
            except Exception as e:
                logger.debug(f"IPC send 실패: {e}")

    def close(self):
        self._sock.close()


class IpcPuller:
    """상대 프로세스에서 메시지를 받는 쪽 (백그라운드 스레드)."""

    def __init__(self, port: int, callback: Callable[[dict], None]):
        import zmq
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PULL)
        self._sock.connect(f"tcp://127.0.0.1:{port}")
        self._sock.setsockopt(zmq.RCVTIMEO, 500)
        self._callback = callback
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="ipc-puller")
        logger.info(f"IPC PULL 연결: {port}")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()

    def _run(self):
        while not self._stop.is_set():
            try:
                data = self._sock.recv_json()
                self._callback(data)
            except Exception:
                pass
