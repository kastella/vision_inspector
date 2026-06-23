"""
app/mes/launcher.py
메인프로세스에서 MES 창 프로세스를 띄우고 IPC로 통신하는 헬퍼
"""
from __future__ import annotations
import dataclasses
import logging
import multiprocessing
import sys
from typing import Callable

from app.core.config import MesConfig

logger = logging.getLogger(__name__)


def _mes_worker(config_dict: dict, watchdog: dict):
    from app.mes.process_main import run
    run(config_dict, watchdog)


class MesLauncher:
    """
    메인프로세스에서 사용.
    - MES 창 프로세스 시작/종료
    - IPC를 통해 MES → 메인으로 오는 데이터 수신 (on_message 콜백)
    - 메인 → MES로 전송 요청
    """

    def __init__(self, config: MesConfig,
                 on_message: Callable[[dict], None] | None = None):
        self.config = config
        self.on_message = on_message
        self._proc: multiprocessing.Process | None = None
        self._ipc_push = None   # 메인→MES
        self._ipc_pull = None   # MES→메인

    def start(self):
        if not self.config.enabled:
            logger.info("MES 비활성화 — 프로세스 미시작")
            return

        # IPC 초기화
        from app.mes.ipc import IpcPusher, IpcPuller
        # push: 메인→MES (pull_port로 바인드)
        self._ipc_push = IpcPusher(self.config.ipc_pull_port)
        # pull: MES→메인 (push_port에서 수신)
        self._ipc_pull = IpcPuller(self.config.ipc_push_port,
                                   callback=self._on_ipc)
        self._ipc_pull.start()

        # 별도 프로세스 시작 — 메인 재실행용 watchdog 정보 동봉
        import os, sys
        cfg_dict = dataclasses.asdict(self.config)
        watchdog = {
            "parent_pid": os.getpid(),
            "python":     sys.executable,
            "argv":       list(sys.argv),
            "cwd":        os.getcwd(),
            "timeout_s":  3.0,
        }
        self._proc = multiprocessing.Process(
            target=_mes_worker,
            args=(cfg_dict, watchdog),
            daemon=False,
            name="mes-window",
        )
        self._proc.start()
        logger.info(f"MES 프로세스 시작 (PID={self._proc.pid})")

    def stop(self):
        if self._ipc_pull:
            self._ipc_pull.stop()
        if self._ipc_push:
            self._ipc_push.close()
        if self._proc and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=3.0)
            logger.info("MES 프로세스 종료")

    def request_vs09(self, commit: str, suffix: str = "0"):
        """특정 커밋 차량 정보 요청. suffix='0' 현재, '1' 다음차."""
        self._send({"type": "VS09_REQ", "commit": commit, "suffix": suffix})

    def lookup_sequence(self, body_number: str = "", commit: str = ""):
        """서열 CSV 조회 요청. 응답은 SEQ_LOOKUP_RESULT 로 on_message 수신."""
        self._send({"type": "SEQ_LOOKUP",
                    "body_number": body_number, "commit": commit})

    def mark_inspected(self, commit: str, status: str):
        """검사 완료 반영 (CSV 상태/타임스탬프 갱신)."""
        self._send({"type": "SEQ_MARK_INSPECTED",
                    "commit": commit, "status": status})

    def reset_sequence_state(self):
        """검사중지 — 서열 매니저 메모리 상태 초기화."""
        self._send({"type": "SEQ_RESET"})

    def send_vs03(self, body_number: str, judgement: str,
                  vision_code: str, timestamp: str = ""):
        """판단결과 전송 (제어 포트)."""
        self._send({
            "type":        "SEND_VS03",
            "body_number": body_number,
            "judgement":   judgement,
            "vision_code": vision_code,
            "timestamp":   timestamp,
        })

    def send_vs15(self, filename: str, vision_code: str, item_code: str,
                  ok_ng: str, body_number: str, image_data: bytes,
                  spare: str = "", retransmit: bool = False):
        """판정 후 이미지 전송 (VS15) 또는 재전송 (VS16)."""
        self._send({
            "type":        "SEND_VS16" if retransmit else "SEND_VS15",
            "filename":    filename,
            "vision_code": vision_code,
            "item_code":   item_code,
            "ok_ng":       ok_ng,
            "body_number": body_number,
            "spare":       spare,
            "data_hex":    image_data.hex(),
        })

    def show_window(self):
        """MES 통신 모니터 창 표시 (백그라운드 → 포어그라운드)."""
        self._send({"type": "SHOW_MES_WINDOW"})

    def hide_window(self):
        self._send({"type": "HIDE_MES_WINDOW"})

    def send_raw(self, raw: str):
        """임의 원문 전송."""
        self._send({"type": "SEND_RAW", "raw": raw})

    def _send(self, payload: dict):
        if self._ipc_push:
            self._ipc_push.send(payload)

    def _on_ipc(self, data: dict):
        if self.on_message:
            self.on_message(data)

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()
