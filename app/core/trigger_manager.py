"""
app/core/trigger_manager.py
트리거 관리자 — DIO 접점 / 거리 센서 / 타이머 백그라운드 감시
"""
from __future__ import annotations
import logging
import queue
import re
import socket
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TriggerEvent:
    trigger_id:    str
    trigger_type:  str           # dio | distance | timer
    camera_indices: list = field(default_factory=list)  # [] = 전체
    meta: dict     = field(default_factory=dict)        # {"distance_mm": 123.4} 등


class TriggerManager:
    """
    recipe.triggers 목록을 읽어 hardware 트리거 워커를 관리한다.

    사용 예:
        mgr = TriggerManager(recipe.triggers)
        if mgr.has_hardware_trigger():
            mgr.start()
            while running:
                ev = mgr.poll(timeout=0.1)
                if ev:
                    pipeline.inspect_once(camera_filter=ev.camera_indices or None)
            mgr.stop()
    """

    def __init__(self, triggers: list):
        self._triggers = triggers
        self._queue: queue.Queue[TriggerEvent] = queue.Queue()
        # DIO 실시간 채널 상태: (trigger_id, {channel: bool})
        self._state_queue: queue.Queue[tuple] = queue.Queue()
        self._stop   = threading.Event()
        self._threads: list[threading.Thread] = []

    def has_hardware_trigger(self) -> bool:
        return any(
            t.enabled and t.type not in ("software",)
            for t in self._triggers
        )

    def start(self):
        self._stop.clear()
        for t in self._triggers:
            if not t.enabled or t.type == "software":
                continue
            fn = {
                "dio":      _run_dio_worker,
                "distance": _run_distance_worker,
            }.get(t.type)
            if fn is None:
                continue
            # DIO 워커에는 state_queue 도 전달, 거리 워커는 기존 인자 유지
            extra = (self._state_queue,) if t.type == "dio" else ()
            th = threading.Thread(
                target=fn,
                args=(t, self._queue, self._stop) + extra,
                daemon=True,
                name=f"trigger-{t.id}",
            )
            th.start()
            self._threads.append(th)
            logger.info(f"트리거 시작: [{t.name}] type={t.type}")

    def software_trigger(self, camera_indices: list | None = None):
        """수동 소프트웨어 트리거 — '단일 검사' 버튼 또는 외부 호출용."""
        ev = TriggerEvent(
            trigger_id="software",
            trigger_type="software",
            camera_indices=camera_indices or [],
        )
        self._queue.put(ev)
        logger.debug("소프트웨어 트리거 실행")

    def poll(self, timeout: float = 0.1) -> TriggerEvent | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def emulate_channels(self, trigger_id: str, states: dict[int, bool]):
        """에뮬레이터 UI에서 채널 상태를 직접 주입.
        UI 시각 피드백은 에뮬레이터가 직접 처리하므로 state_queue는 사용하지 않음."""

        # 해당 트리거 찾기
        trigger = next((t for t in self._triggers if t.id == trigger_id), None)
        if trigger is None:
            logger.warning(f"emulate_channels: trigger_id '{trigger_id}' 없음")
            return
        if not trigger.enabled:
            logger.debug(f"emulate_channels: [{trigger.name}] 비활성화됨")
            return

        # 이전 에뮬레이션 상태 (엣지 감지용)
        if not hasattr(self, "_emul_prev"):
            self._emul_prev: dict[str, dict[int, bool]] = {}
        prev = self._emul_prev.get(trigger_id, {})

        if not trigger.dio_trigger_channels:
            logger.warning(
                f"에뮬 [{trigger.name}]: 트리거 채널 미설정"
                f" — 강제 트리거를 사용하거나 접점을 설정하세요"
            )

        prev_prereq = _prereq_satisfied(trigger, prev) if prev else False
        curr_prereq = _prereq_satisfied(trigger, states)

        if not curr_prereq and trigger.dio_prereq_channels:
            missing = [ch for ch in trigger.dio_prereq_channels
                       if not states.get(ch, False)]
            logger.debug(f"에뮬 [{trigger.name}]: 사전조건 미충족 — ch{missing} OFF")

        fired_chs = []
        for ch in trigger.dio_trigger_channels:
            curr = states.get(ch, False)
            prev_val = prev.get(ch, False)

            # ① 트리거 채널 상승 엣지 (사전조건 충족 중)
            if curr_prereq and _edge_hit(prev_val, curr, trigger.dio_edge):
                fired_chs.append(ch)
                logger.debug(f"에뮬 [{trigger.name}]: ch{ch} 엣지 감지 ({trigger.dio_edge})")

            # ② 사전조건이 방금 충족됐고 트리거 채널이 이미 ON인 경우
            elif not prev_prereq and curr_prereq and curr:
                fired_chs.append(ch)
                logger.debug(f"에뮬 [{trigger.name}]: ch{ch} 사전조건 충족으로 발화")

        self._emul_prev[trigger_id] = dict(states)

        if fired_chs:
            self._queue.put(TriggerEvent(trigger_id, "dio", list(trigger.camera_indices)))
            logger.info(
                f"에뮬레이터 트리거 실행: [{trigger.name}]  채널={fired_chs}"
            )

    def poll_state(self) -> tuple[str, dict] | None:
        """DIO 실시간 채널 상태 업데이트를 꺼냄 (non-blocking).
        Returns (trigger_id, {channel_index: bool}) or None."""
        try:
            return self._state_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()
        # 블로킹된 poll() 을 깨우기 위해 더미 이벤트 삽입
        self._queue.put(TriggerEvent("__stop__", "__stop__"))
        for th in self._threads:
            th.join(timeout=2.0)
        self._threads.clear()
        logger.info("트리거 관리자 종료")


# ─────────────────────────────────────────────
# DIO 워커
#
# 동작 방식:
#   - dio_prereq_channels: 이 채널들이 모두 ON이어야 트리거 대기 상태
#   - dio_trigger_channels: 이 채널 중 하나에 엣지가 오면 (사전조건 충족 시) 트리거 실행
# ─────────────────────────────────────────────

def _run_dio_worker(trigger, q: queue.Queue, stop: threading.Event,
                    state_q: queue.Queue | None = None):
    _PROTO_FN = {
        "modbus_tcp":    _dio_modbus_tcp,
        "modbus_rtu":    _dio_modbus_rtu,
        "advantech_usb": _dio_advantech_usb,
        "digital_in":    _dio_serial_digital,
    }
    fn = _PROTO_FN.get(trigger.dio_protocol)
    if fn is None:
        logger.warning(
            f"DIO 트리거 [{trigger.name}]: 알 수 없는 프로토콜 "
            f"'{trigger.dio_protocol}' — 건너뜀"
        )
        return
    try:
        fn(trigger, q, stop, state_q)
    except ImportError as e:
        logger.warning(f"DIO 트리거 [{trigger.name}]: 라이브러리 없음 — {e}")
    except Exception as e:
        logger.error(f"DIO 트리거 [{trigger.name}] 오류: {e}", exc_info=True)


def _all_channels(trigger) -> list[int]:
    """읽어야 할 전체 채널 목록 (prereq + trigger 합집합)."""
    return list(set(list(trigger.dio_prereq_channels) + list(trigger.dio_trigger_channels)))


def _prereq_satisfied(trigger, states: dict[int, bool]) -> bool:
    """사전조건 채널이 모두 ON이면 True."""
    return all(states.get(ch, False) for ch in trigger.dio_prereq_channels)


def _push_state(state_q, trigger_id: str, states: dict,
                prev: dict, last_push: list) -> dict:
    """채널 상태가 변했거나 0.5초 이상 지났으면 state_q에 push. prev 업데이트 후 반환."""
    if state_q is None:
        return prev
    now = time.time()
    if states != prev or (now - last_push[0]) >= 0.5:
        state_q.put((trigger_id, dict(states)))
        last_push[0] = now
        return dict(states)
    return prev


def _dio_modbus_tcp(trigger, q, stop, state_q=None):
    from pymodbus.client import ModbusTcpClient  # type: ignore
    host, _, port_str = trigger.dio_port.rpartition(":")
    port   = int(port_str) if port_str.isdigit() else 502
    client = ModbusTcpClient(host=host or trigger.dio_port, port=port)
    if not client.connect():
        logger.warning(f"Modbus TCP 연결 실패: {trigger.dio_port}")
        return

    channels  = _all_channels(trigger)
    if not channels:
        logger.warning(f"DIO [{trigger.name}]: 채널 미설정")
        return

    base       = min(channels)
    span       = max(channels) - base + 1
    debounce   = trigger.dio_debounce_ms / 1000.0
    prev_trig  = {ch: False for ch in trigger.dio_trigger_channels}
    prev_state: dict = {}
    last_push  = [0.0]

    try:
        while not stop.is_set():
            rr = client.read_coils(base, count=span)
            if rr.isError():
                time.sleep(0.05)
                continue

            states = {base + i: bool(rr.bits[i]) for i in range(span)}
            prev_state = _push_state(state_q, trigger.id, states, prev_state, last_push)
            prereq = _prereq_satisfied(trigger, states)

            fired_chs = []
            for ch in trigger.dio_trigger_channels:
                curr = states.get(ch, False)
                if prereq and _edge_hit(prev_trig.get(ch, False), curr, trigger.dio_edge):
                    fired_chs.append(ch)
                prev_trig[ch] = curr

            if fired_chs:
                if debounce > 0:
                    time.sleep(debounce)
                    rr2 = client.read_coils(base, count=span)
                    if rr2.isError():
                        continue
                    states2 = {base + i: bool(rr2.bits[i]) for i in range(span)}
                    if not _prereq_satisfied(trigger, states2):
                        continue
                q.put(TriggerEvent(trigger.id, "dio", list(trigger.camera_indices)))
                logger.info(
                    f"DIO 트리거 발화: [{trigger.name}]  "
                    f"채널={fired_chs}  엣지={trigger.dio_edge}"
                )

            time.sleep(0.01)
    finally:
        client.close()


def _dio_modbus_rtu(trigger, q, stop, state_q=None):
    from pymodbus.client import ModbusSerialClient  # type: ignore
    client = ModbusSerialClient(port=trigger.dio_port, baudrate=9600, method="rtu")
    if not client.connect():
        logger.warning(f"Modbus RTU 연결 실패: {trigger.dio_port}")
        return

    channels  = _all_channels(trigger)
    if not channels:
        return

    base       = min(channels)
    span       = max(channels) - base + 1
    debounce   = trigger.dio_debounce_ms / 1000.0
    prev_trig  = {ch: False for ch in trigger.dio_trigger_channels}
    prev_state: dict = {}
    last_push  = [0.0]

    try:
        while not stop.is_set():
            rr = client.read_coils(base, count=span)
            if rr.isError():
                time.sleep(0.05)
                continue

            states = {base + i: bool(rr.bits[i]) for i in range(span)}
            prev_state = _push_state(state_q, trigger.id, states, prev_state, last_push)
            prereq = _prereq_satisfied(trigger, states)

            fired_chs = []
            for ch in trigger.dio_trigger_channels:
                curr = states.get(ch, False)
                if prereq and _edge_hit(prev_trig.get(ch, False), curr, trigger.dio_edge):
                    fired_chs.append(ch)
                prev_trig[ch] = curr

            if fired_chs:
                if debounce > 0:
                    time.sleep(debounce)
                q.put(TriggerEvent(trigger.id, "dio", list(trigger.camera_indices)))
                logger.info(
                    f"DIO 트리거 발화: [{trigger.name}]  "
                    f"채널={fired_chs}  엣지={trigger.dio_edge}"
                )

            time.sleep(0.01)
    finally:
        client.close()


def _dio_serial_digital(trigger, q, stop, state_q=None):
    """
    시리얼에서 한 줄씩 읽어 채널 상태 업데이트.
    지원 프로토콜 형식:
      'CH2:1\\n'  — 채널 2번 ON
      'CH2:0\\n'  — 채널 2번 OFF
      '1\\n'      — 채널 0번 (단일 채널) ON
    """
    import serial  # type: ignore
    try:
        ser = serial.Serial(trigger.dio_port, baudrate=9600, timeout=0.2)
    except Exception as e:
        logger.warning(f"시리얼 DIO 열기 실패 [{trigger.dio_port}]: {e}")
        return

    debounce   = trigger.dio_debounce_ms / 1000.0
    states: dict = {}                                        # {channel: bool}
    prev_trig  = {ch: False for ch in trigger.dio_trigger_channels}
    prev_state: dict = {}
    last_push  = [0.0]

    try:
        while not stop.is_set():
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue

            # 'CH2:1' or '1'
            if ":" in line:
                ch_str, _, val_str = line.partition(":")
                try:
                    ch = int(ch_str.strip().lstrip("CHch"))
                except ValueError:
                    continue
                val = val_str.strip() == "1"
            else:
                ch  = 0
                val = line.strip() == "1"

            states[ch] = val
            prev_state = _push_state(state_q, trigger.id, states, prev_state, last_push)
            prereq = _prereq_satisfied(trigger, states)

            if ch in trigger.dio_trigger_channels:
                prev_val = prev_trig.get(ch, False)
                if prereq and _edge_hit(prev_val, val, trigger.dio_edge):
                    if debounce > 0:
                        time.sleep(debounce)
                    q.put(TriggerEvent(trigger.id, "dio", list(trigger.camera_indices)))
                    logger.info(
                        f"DIO 트리거 발화: [{trigger.name}]  "
                        f"채널={ch}  엣지={trigger.dio_edge}"
                    )
                prev_trig[ch] = val
    finally:
        ser.close()


# ─────────────────────────────────────────────
# Advantech DIO 워커 (DAQNavi / biodaq) — PCI / USB 공용
#
# 지원 장치: PCI-1730U, PCI-1750, USB-4750, USB-4761 등 Advantech DAQNavi 지원 DIO 시리즈
# 의존성: pip install biodaq  (Windows 전용, Advantech DAQNavi 드라이버 설치 필요)
#
# dio_port 필드를 장치 설명 문자열로 사용:
#   "PCI-1730U,BID#0"  ← 첫 번째 PCI-1730U 카드
#   "USB-4750,BID#0"   ← 첫 번째 USB-4750 장치
#   BID#N 은 슬롯/연결 순서 (0부터, 여러 장 꽂혀 있을 때 구분)
#
# 채널 매핑 (32ch 기준):
#   CH 0– 7  → Port 0
#   CH 8–15  → Port 1
#   CH16–23  → Port 2
#   CH24–31  → Port 3
# ─────────────────────────────────────────────

def _dio_advantech_usb(trigger, q: queue.Queue, stop: threading.Event,
                       state_q: queue.Queue | None = None):
    """
    Advantech DAQNavi InstantDiCtrl 를 이용한 USB DIO 폴링 워커.
    biodaq 패키지가 없거나 Windows 가 아니면 즉시 경고 후 반환.
    """
    import sys
    if sys.platform != "win32":
        logger.warning(f"Advantech USB DIO [{trigger.name}]: Windows 전용 — 건너뜀")
        return

    try:
        from biodaq.BDaq import InstantDiCtrl, ErrorCode  # type: ignore
    except ImportError:
        raise ImportError(
            "biodaq 패키지 미설치. 'pip install biodaq' 후 "
            "Advantech DAQNavi 드라이버를 설치하세요."
        )

    device_desc = trigger.dio_port.strip() or "USB-1730,BID#0"
    di_ctrl = InstantDiCtrl(device_desc)

    ret = di_ctrl.Open()
    if ret != ErrorCode.Success:
        logger.error(
            f"Advantech USB DIO 열기 실패 [{device_desc}]: "
            f"ErrorCode={ret}  (장치 연결 및 드라이버 확인)"
        )
        return

    logger.info(f"Advantech USB DIO 연결: [{device_desc}]")

    channels  = _all_channels(trigger)
    if not channels:
        logger.warning(f"Advantech DIO [{trigger.name}]: 채널 미설정")
        di_ctrl.Close()
        return

    # 읽어야 할 포트 범위 결정
    min_port   = min(channels) // 8
    max_port   = max(channels) // 8
    port_cnt   = max_port - min_port + 1
    debounce   = trigger.dio_debounce_ms / 1000.0
    prev_trig  = {ch: False for ch in trigger.dio_trigger_channels}
    prev_state: dict = {}
    last_push  = [0.0]

    try:
        while not stop.is_set():
            ret, port_data = di_ctrl.Read(min_port, port_cnt)
            if ret != ErrorCode.Success:
                time.sleep(0.05)
                continue

            # port_data: list[int], 각 원소 = 8채널 비트맵
            def _ch_state(ch: int) -> bool:
                port = ch // 8 - min_port
                bit  = ch % 8
                if port < 0 or port >= len(port_data):
                    return False
                return bool((port_data[port] >> bit) & 1)

            states = {ch: _ch_state(ch) for ch in channels}
            prev_state = _push_state(state_q, trigger.id, states, prev_state, last_push)
            prereq = _prereq_satisfied(trigger, states)

            fired_chs = []
            for ch in trigger.dio_trigger_channels:
                curr = states.get(ch, False)
                if prereq and _edge_hit(prev_trig.get(ch, False), curr, trigger.dio_edge):
                    fired_chs.append(ch)
                prev_trig[ch] = curr

            if fired_chs:
                if debounce > 0:
                    time.sleep(debounce)
                    ret2, pd2 = di_ctrl.Read(min_port, port_cnt)
                    if ret2 == ErrorCode.Success:
                        states2 = {}
                        for ch in channels:
                            port = ch // 8 - min_port
                            bit  = ch % 8
                            states2[ch] = bool((pd2[port] >> bit) & 1) if 0 <= port < len(pd2) else False
                        if not _prereq_satisfied(trigger, states2):
                            continue
                q.put(TriggerEvent(trigger.id, "dio", list(trigger.camera_indices)))
                logger.info(
                    f"DIO 트리거 발화: [{trigger.name}]  "
                    f"채널={fired_chs}  엣지={trigger.dio_edge}"
                )

            time.sleep(0.005)   # 5 ms 폴링 (USB 1730 응답 속도 고려)
    finally:
        di_ctrl.Close()
        logger.info(f"Advantech USB DIO 닫힘: [{device_desc}]")


# ─────────────────────────────────────────────
# 거리 센서 워커
# ─────────────────────────────────────────────

def _run_distance_worker(trigger, q: queue.Queue, stop: threading.Event):
    try:
        if trigger.dist_protocol == "serial":
            _dist_serial(trigger, q, stop)
        else:
            _dist_tcp(trigger, q, stop)
    except ImportError as e:
        logger.warning(f"거리 트리거 [{trigger.name}]: 라이브러리 없음 — {e}")
    except Exception as e:
        logger.error(f"거리 트리거 [{trigger.name}] 오류: {e}", exc_info=True)


def _dist_serial(trigger, q, stop):
    import serial  # type: ignore
    try:
        ser = serial.Serial(trigger.dist_port, baudrate=trigger.dist_baudrate, timeout=0.2)
    except Exception as e:
        logger.warning(f"거리 시리얼 열기 실패 [{trigger.dist_port}]: {e}")
        return
    lo, hi = _window(trigger)
    prev_in = False
    try:
        while not stop.is_set():
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue
            dist = _parse_float(line)
            if dist is None:
                continue
            curr_in = lo <= dist <= hi
            if _window_entered(prev_in, curr_in, trigger.dist_direction, dist, lo, hi):
                q.put(TriggerEvent(trigger.id, "distance",
                                   list(trigger.camera_indices),
                                   {"distance_mm": dist}))
                logger.debug(f"거리 트리거 실행: {trigger.name}  {dist:.2f}mm")
            prev_in = curr_in
    finally:
        ser.close()


def _dist_tcp(trigger, q, stop):
    host, _, port_str = trigger.dist_port.rpartition(":")
    port = int(port_str) if port_str.isdigit() else 9000
    lo, hi = _window(trigger)
    prev_in = False
    while not stop.is_set():
        try:
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(0.5)
                buf = b""
                while not stop.is_set():
                    try:
                        chunk = sock.recv(256)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line_b, buf = buf.split(b"\n", 1)
                            dist = _parse_float(line_b.decode(errors="ignore").strip())
                            if dist is None:
                                continue
                            curr_in = lo <= dist <= hi
                            if _window_entered(prev_in, curr_in, trigger.dist_direction, dist, lo, hi):
                                q.put(TriggerEvent(trigger.id, "distance",
                                                   list(trigger.camera_indices),
                                                   {"distance_mm": dist}))
                            prev_in = curr_in
                    except socket.timeout:
                        continue
        except Exception as e:
            logger.warning(f"거리 TCP [{trigger.dist_port}] 연결 오류: {e}")
            if not stop.is_set():
                stop.wait(timeout=2.0)


# ─────────────────────────────────────────────
# 공통 유틸
# ─────────────────────────────────────────────

def _edge_hit(prev: bool, curr: bool, edge: str) -> bool:
    if edge == "rising":  return not prev and curr
    if edge == "falling": return prev and not curr
    return prev != curr


def _window(trigger) -> tuple[float, float]:
    lo = trigger.dist_threshold_mm - trigger.dist_window_mm
    hi = trigger.dist_threshold_mm + trigger.dist_window_mm
    return lo, hi


def _window_entered(prev_in: bool, curr_in: bool,
                    direction: str, value: float,
                    lo: float, hi: float) -> bool:
    if prev_in or not curr_in:
        return False
    if direction == "any":
        return True
    mid = (lo + hi) / 2
    if direction == "rising":  return value >= mid
    return value < mid   # falling


def _parse_float(text: str) -> float | None:
    m = re.search(r"[-+]?\d+\.?\d*", text)
    if m:
        try:
            return float(m.group())
        except ValueError:
            pass
    return None


# ─────────────────────────────────────────────
# 트리거 저장소 (구 app/core/trigger_repository.py)
# ─────────────────────────────────────────────
import json
from dataclasses import asdict, is_dataclass
from app.core.config import CONFIGS_DIR

_TRIGGERS_FILE = CONFIGS_DIR / "triggers.json"


class TriggerRepository:
    _instance: "TriggerRepository | None" = None

    def __init__(self):
        self._triggers: list = []   # list[dict]
        self.load()

    @classmethod
    def instance(cls) -> "TriggerRepository":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls):
        cls._instance = None

    @property
    def all(self) -> list[dict]:
        return list(self._triggers)

    def save_all(self, triggers: list):
        """triggers: list[TriggerItem dataclass] 또는 list[dict]"""
        self._triggers = [
            asdict(t) if is_dataclass(t) else dict(t)
            for t in triggers
        ]
        _TRIGGERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _TRIGGERS_FILE.write_text(
            json.dumps(self._triggers, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(f"트리거 저장 완료: {len(self._triggers)}개")

    def load(self):
        if not _TRIGGERS_FILE.exists():
            self._triggers = []
            return
        try:
            self._triggers = json.loads(_TRIGGERS_FILE.read_text(encoding="utf-8"))
            logger.info(f"트리거 로드: {len(self._triggers)}개")
        except Exception as e:
            logger.warning(f"triggers.json 로드 실패: {e}")
            self._triggers = []

    def migrate_from_vehicle_types(self, vt_list: list) -> bool:
        """
        VehicleType 목록에서 triggers 필드를 꺼내 triggers.json 최초 생성.
        파일이 이미 있으면 무시.
        """
        if _TRIGGERS_FILE.exists():
            return False
        for vt in vt_list:
            triggers = getattr(vt, "triggers", []) or []
            if triggers:
                self._triggers = [
                    asdict(t) if is_dataclass(t) else dict(t)
                    for t in triggers
                ]
                _TRIGGERS_FILE.parent.mkdir(parents=True, exist_ok=True)
                _TRIGGERS_FILE.write_text(
                    json.dumps(self._triggers, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                logger.info(f"triggers.json 최초 생성 (마이그레이션): {len(self._triggers)}개")
                return True
        # 트리거가 아무 차종에도 없으면 빈 파일 생성
        _TRIGGERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _TRIGGERS_FILE.write_text("[]", encoding="utf-8")
        return False
