"""
app/mes/sequence_manager.py
서열 관리자 — MES에서 당긴 VS08 차량 서열을 CSV에 영속 저장하고,
body_number / commit 이중 인덱스로 빠르게 조회.

동작:
  - VS08 수신 시 save() — CSV 추가 + 인메모리 인덱스 갱신
  - 검사 시 lookup_by_body / lookup_by_commit — 먼저 메모리, 없으면 MES 요청
  - 3초 주기로 "다음차 커밋" 당기기 (queue_forward 까지)
  - 보존 정책: retention_count + retention_days (OR 조건으로 삭제)
  - "검사중지" 호출 시 메모리 current/next commit 초기화
"""
from __future__ import annotations
import csv
import logging
import platform
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


CSV_COLUMNS = [
    "body_number", "commit", "options",
    "int_color", "ext_color",
    "p_codes", "q_codes",
    "received_at", "inspected_at", "status",
]

CODE_SEP = "|"      # p_codes / q_codes CSV 내부 구분자


@dataclass
class SequenceRow:
    body_number: str = ""
    commit:      str = ""
    options:     str = ""
    int_color:   str = ""
    ext_color:   str = ""
    p_codes:     list[str] = field(default_factory=list)
    q_codes:     list[str] = field(default_factory=list)
    received_at: str = ""           # ISO datetime
    inspected_at: str = ""          # 비어있으면 미검사
    status:      str = ""           # "" | "OK" | "NG"

    @classmethod
    def from_vs08(cls, info: dict) -> "SequenceRow":
        return cls(
            body_number=info.get("body_number", ""),
            commit=info.get("commit", ""),
            options=info.get("options", ""),
            int_color=info.get("int_color", ""),
            ext_color=info.get("ext_color", ""),
            p_codes=list(info.get("p_codes", [])),
            q_codes=list(info.get("q_codes", [])),
            received_at=datetime.now().isoformat(timespec="seconds"),
        )

    def to_csv_dict(self) -> dict:
        d = asdict(self)
        d["p_codes"] = CODE_SEP.join(self.p_codes)
        d["q_codes"] = CODE_SEP.join(self.q_codes)
        return d

    @classmethod
    def from_csv_dict(cls, d: dict) -> "SequenceRow":
        return cls(
            body_number=d.get("body_number", ""),
            commit=d.get("commit", ""),
            options=d.get("options", ""),
            int_color=d.get("int_color", ""),
            ext_color=d.get("ext_color", ""),
            p_codes=[c for c in d.get("p_codes", "").split(CODE_SEP) if c],
            q_codes=[c for c in d.get("q_codes", "").split(CODE_SEP) if c],
            received_at=d.get("received_at", ""),
            inspected_at=d.get("inspected_at", ""),
            status=d.get("status", ""),
        )


def default_csv_dir() -> Path:
    """OS별 기본 서열 CSV 디렉터리."""
    if platform.system() == "Windows":
        return Path(r"C:\VISION\STS")
    return Path.home() / "VISION" / "STS"


def _commit_delta(a: str, b: str) -> int:
    """b - a (양쪽 4자리 숫자 문자열 가정). 실패 시 0."""
    try:
        return int(b) - int(a)
    except (ValueError, TypeError):
        return 0


def next_commit(commit: str) -> str:
    """커밋번호 +1 (4자리 0패딩). 숫자 아닐 경우 빈문자열."""
    try:
        return f"{int(commit) + 1:04d}"
    except (ValueError, TypeError):
        return ""


class SequenceManager:
    """
    서열 CSV 저장소 + 인메모리 인덱스.
    request_cb(commit, suffix): MES로 VS09 요청을 내보낼 콜백.
    """
    FILE_NAME = "sequence.csv"

    def __init__(self,
                 csv_dir: str = "",
                 queue_forward: int = 200,
                 queue_backward: int = 1000,
                 retention_count: int = 1000,
                 retention_days: int = 7,
                 poll_interval_ms: int = 3000,
                 request_cb: Optional[Callable[[str, str], None]] = None):
        self.csv_path = (Path(csv_dir) if csv_dir else default_csv_dir()) / self.FILE_NAME
        self.queue_forward   = queue_forward
        self.queue_backward  = queue_backward
        self.retention_count = retention_count
        self.retention_days  = retention_days
        self.poll_interval   = poll_interval_ms / 1000.0
        self.request_cb      = request_cb

        self._lock = threading.RLock()
        self._by_body:   dict[str, SequenceRow] = {}
        self._by_commit: dict[str, SequenceRow] = {}

        # 인메모리 전역 상태 (검사중지 시 초기화)
        self.current_commit: str = ""        # 방금 검사한 차
        self.next_commit:    str = ""        # 그 다음 차 (OCR 실패 시 fallback)

        # 서열 당기기용
        # pending: 요청 보냈으나 응답 미도착 커밋 → {commit: last_sent_monotonic}
        self._pending: dict[str, float] = {}
        self._pull_anchor: str = ""          # 이 커밋 뒤로 queue_forward 까지 채움
        # 응답 없을 때 같은 커밋 재요청까지 대기 시간 (초)
        self._retry_after_s: float = max(self.poll_interval, 3.0)
        self._stop = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None

        self._load()

    # ─────────────────────────────────────────
    # CSV I/O
    # ─────────────────────────────────────────
    def _load(self):
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            return
        try:
            with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f)
                for d in rd:
                    row = SequenceRow.from_csv_dict(d)
                    self._index(row)
            logger.info(f"서열 CSV 로드 완료: {len(self._by_commit)}건")
        except Exception as e:
            logger.error(f"서열 CSV 로드 실패: {e}")

    def _rewrite_all(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(self._by_commit.values())
        rows.sort(key=lambda r: r.received_at)
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            wr.writeheader()
            for r in rows:
                wr.writerow(r.to_csv_dict())

    def _append_row(self, row: SequenceRow):
        new_file = not self.csv_path.exists()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new_file:
                wr.writeheader()
            wr.writerow(row.to_csv_dict())

    # ─────────────────────────────────────────
    # 인덱싱
    # ─────────────────────────────────────────
    def _index(self, row: SequenceRow):
        if row.body_number:
            self._by_body[row.body_number] = row
        if row.commit:
            self._by_commit[row.commit] = row

    def save(self, info: dict) -> SequenceRow:
        """VS08 수신 시 호출. 기존 row 있으면 갱신, 없으면 추가."""
        row = SequenceRow.from_vs08(info)
        with self._lock:
            existing = self._by_commit.get(row.commit)
            if existing:
                # 기존 유지하되 최신 정보로 갱신
                existing.body_number = row.body_number or existing.body_number
                existing.options     = row.options     or existing.options
                existing.int_color   = row.int_color   or existing.int_color
                existing.ext_color   = row.ext_color   or existing.ext_color
                existing.p_codes     = row.p_codes     or existing.p_codes
                existing.q_codes     = row.q_codes     or existing.q_codes
                existing.received_at = row.received_at
                self._index(existing)
                self._rewrite_all()
                row = existing
            else:
                self._index(row)
                self._append_row(row)
                self._apply_retention()
            self._pending.pop(row.commit, None)
            # 순차 모드 — 방금 받은 커밋이 현재 앵커+1 이면 앵커 전진
            if (self._pull_anchor
                    and _commit_delta(self._pull_anchor, row.commit) == 1):
                self._pull_anchor = row.commit
                # 전진한 앵커에 대한 이전 pending도 정리
                self._pending.pop(self._pull_anchor, None)
        return row

    # ─────────────────────────────────────────
    # 조회
    # ─────────────────────────────────────────
    def lookup_by_body(self, body_number: str) -> Optional[SequenceRow]:
        with self._lock:
            return self._by_body.get(body_number)

    def lookup_by_commit(self, commit: str) -> Optional[SequenceRow]:
        with self._lock:
            return self._by_commit.get(commit)

    def mark_inspected(self, commit: str, status: str):
        with self._lock:
            row = self._by_commit.get(commit)
            if not row:
                return
            row.inspected_at = datetime.now().isoformat(timespec="seconds")
            row.status = status
            self.current_commit = commit
            self.next_commit    = next_commit(commit)
            self._rewrite_all()

    # ─────────────────────────────────────────
    # 요청/폴링
    # ─────────────────────────────────────────
    def request_current(self, commit: str):
        """해당 커밋의 차량 정보를 MES에 즉시 요청 (suffix '0')."""
        import time
        if self.request_cb and commit:
            self.request_cb(commit, "0")
            with self._lock:
                self._pending[commit] = time.monotonic()

    def request_next(self, commit: str):
        """해당 커밋의 '다음차'를 요청 (suffix '1')."""
        if self.request_cb and commit:
            self.request_cb(commit, "1")

    def set_pull_anchor(self, commit: str):
        """이 커밋을 기준으로 forward 개수만큼 앞으로 당기기 시작."""
        with self._lock:
            self._pull_anchor = commit

    def reset_inspection_state(self):
        """검사중지 — 메모리 상태 초기화 (CSV는 건드리지 않음)."""
        with self._lock:
            self.current_commit = ""
            self.next_commit    = ""
            self._pending.clear()
            self._pull_anchor   = ""

    def start_polling(self):
        if self._poll_thread and self._poll_thread.is_alive():
            return
        self._stop.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="seq-pull")
        self._poll_thread.start()

    def stop_polling(self):
        self._stop.set()
        if self._poll_thread:
            self._poll_thread.join(timeout=4.0)

    def _poll_loop(self):
        while not self._stop.is_set():
            try:
                self._pull_forward_once()
            except Exception as e:
                logger.error(f"서열 당기기 오류: {e}")
            self._stop.wait(self.poll_interval)

    def _pull_forward_once(self):
        """순차 모드 — 서버가 'anchor의 다음 차' 요청(suffix='1')만 처리하므로
        앵커 커밋으로 VS09(suffix='1') 한 건만 보낸다.
        응답 없으면 같은 앵커로 계속 재요청, 응답 수신 시 save()에서 앵커 전진."""
        import time
        now = time.monotonic()
        with self._lock:
            if not self.request_cb or not self._pull_anchor:
                return
            anchor = self._pull_anchor

            # queue_forward 범위 초과 시 대기
            already = sum(1 for k in self._by_commit
                          if _commit_delta(anchor, k) > 0)
            if already >= self.queue_forward:
                return

            last_sent = self._pending.get(anchor, 0.0)
            if anchor in self._pending and now - last_sent < self._retry_after_s:
                return  # 아직 대기 시간 남음

            self.request_cb(anchor, "1")   # "다음차"
            self._pending[anchor] = now
            if last_sent:
                logger.debug(f"서열 재요청 anchor={anchor} (+1)")

    # ─────────────────────────────────────────
    # 보존 정책
    # ─────────────────────────────────────────
    def _apply_retention(self):
        """retention_count + retention_days — OR 조건으로 삭제."""
        removed = 0
        cutoff_dt = datetime.now() - timedelta(days=self.retention_days)
        # 1) 기간 초과 삭제 (검사 완료된 행만)
        to_delete: list[str] = []
        for commit, row in self._by_commit.items():
            if not row.inspected_at:
                continue
            try:
                if datetime.fromisoformat(row.inspected_at) < cutoff_dt:
                    to_delete.append(commit)
            except Exception:
                pass
        for c in to_delete:
            self._drop(c)
            removed += 1

        # 2) 건수 초과 — 검사완료된 오래된 것부터 삭제
        if len(self._by_commit) > self.retention_count:
            done = sorted(
                [r for r in self._by_commit.values() if r.inspected_at],
                key=lambda r: r.inspected_at)
            excess = len(self._by_commit) - self.retention_count
            for r in done[:excess]:
                self._drop(r.commit)
                removed += 1

        if removed:
            self._rewrite_all()
            logger.info(f"서열 보존 정책: {removed}건 삭제")

    def _drop(self, commit: str):
        row = self._by_commit.pop(commit, None)
        if row and row.body_number in self._by_body:
            if self._by_body[row.body_number].commit == commit:
                del self._by_body[row.body_number]

    # ─────────────────────────────────────────
    # 통계
    # ─────────────────────────────────────────
    def stats(self) -> dict:
        with self._lock:
            total     = len(self._by_commit)
            inspected = sum(1 for r in self._by_commit.values() if r.inspected_at)
            return {
                "total":           total,
                "inspected":       inspected,
                "pending_pull":    len(self._pending),
                "current_commit":  self.current_commit,
                "next_commit":     self.next_commit,
                "csv_path":        str(self.csv_path),
            }
