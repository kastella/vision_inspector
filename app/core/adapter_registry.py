"""
app/core/adapter_registry.py

★ 전역 어댑터 풀 ★
프로그램 시작 시 모든 차종의 모델을 백그라운드에서 미리 로드한다.
파이프라인은 검사 시 여기서 이미 로드된 어댑터를 꺼내 쓴다.
"""
from __future__ import annotations
import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal, QThread

from app.inference.adapter import BaseInferenceAdapter, create_adapter
from app.core.recipe import CameraConfig, InspectionTool, InferenceConfig

if TYPE_CHECKING:
    from app.core.vehicle_type import VehicleType

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 백그라운드 로더 워커
# ─────────────────────────────────────────────
_NON_ADAPTER = {"none", "ocr", "caliper", ""}   # 어댑터가 필요 없는 엔진


class _LoadWorker(QObject):
    progress = Signal(int, int, str)   # current, total, message
    finished = Signal(dict)            # {vt_id: {tool_id: adapter}}

    def __init__(self, vehicle_types: list):
        super().__init__()
        self._vts = vehicle_types

    def run(self):
        all_adapters: dict[str, dict[str, BaseInferenceAdapter]] = {}

        total   = sum(
            sum(1 for td in vt.tools
                if td.get("engine", "none") not in _NON_ADAPTER)
            for vt in self._vts
        )
        current = 0

        from app.camera.manager import CameraRepository
        _cam_repo = CameraRepository.instance()

        try:
            for vt in self._vts:
                vt_adapters: dict[str, BaseInferenceAdapter] = {}
                px_mm_list: list[float] = [c.px_per_mm for c in _cam_repo.all]

                for tool_dict in vt.tools:
                    try:
                        tool = InspectionTool(**tool_dict)
                    except Exception as e:
                        logger.warning(f"툴 파싱 오류 [{vt.name}]: {e}")
                        continue

                    if tool.engine in _NON_ADAPTER:
                        continue   # OCR/caliper/none 은 어댑터 없음

                    current += 1
                    self.progress.emit(
                        current, max(total, 1),
                        f"{tool.name or tool.id}  ({tool.engine})"
                    )

                    cam_idx   = tool.camera_index
                    cam_px_mm = px_mm_list[cam_idx] if cam_idx < len(px_mm_list) else 1.0

                    inf_cfg = InferenceConfig(
                        engine=tool.engine,
                        model_path=tool.model_path,
                        confidence_threshold=tool.confidence_threshold,
                        iou_threshold=tool.iou_threshold,
                        device=tool.device,
                        roi=list(tool.roi),
                        ok_classes=list(tool.ok_classes),
                        px_per_mm=cam_px_mm,
                    )

                    adapter = create_adapter(inf_cfg, cam_idx)
                    if adapter.load():
                        vt_adapters[tool.id] = adapter
                        logger.info(f"  ✓ [{vt.name}] {tool.id} ({tool.engine})")
                    else:
                        logger.warning(f"  ✗ [{vt.name}] {tool.id} 로드 실패")

                all_adapters[vt.id] = vt_adapters
        finally:
            self.finished.emit(all_adapters)


# ─────────────────────────────────────────────
# AdapterRegistry 싱글턴
# ─────────────────────────────────────────────
class AdapterRegistry(QObject):
    """
    전역 어댑터 풀.

    사용 예:
        reg = AdapterRegistry.instance()
        reg.load_progress.connect(status_bar.showMessage)
        reg.load_complete.connect(on_ready)
        reg.load_all_async(vt_repo.all)
        ...
        adapters = reg.get_adapters(vt_id)   # {tool_id: adapter}
    """

    load_progress = Signal(int, int, str)   # current, total, message
    load_complete = Signal()

    _instance: "AdapterRegistry | None" = None

    def __init__(self):
        super().__init__()
        # {vt_id: {tool_id: adapter}}
        self._adapters: dict[str, dict[str, BaseInferenceAdapter]] = {}
        self._thread: QThread | None = None
        self._worker: _LoadWorker | None = None

    @classmethod
    def instance(cls) -> "AdapterRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── 전체 비동기 로드 ──────────────────────────
    def load_all_async(self, vehicle_types: list) -> None:
        """
        모든 차종의 어댑터를 백그라운드 스레드로 로드한다.
        완료 시 load_complete 시그널 발생.
        """
        if self._thread and self._thread.isRunning():
            return

        self._worker = _LoadWorker(vehicle_types)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.load_progress)
        self._worker.finished.connect(self._on_loaded)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()
        logger.info(f"어댑터 백그라운드 로드 시작 ({len(vehicle_types)}개 차종)")

    def _on_loaded(self, adapters: dict) -> None:
        self._adapters.update(adapters)
        # _thread / _worker 는 Qt deleteLater 로 정리됨 — 여기서 None 대입하면
        # Python GC 가 C++ QThread 를 즉시 파괴해 "Destroyed while running" 발생
        total = sum(len(v) for v in self._adapters.values())
        logger.info(f"어댑터 전체 로드 완료: {total}개")
        self.load_complete.emit()

    # ── 어댑터 조회 ───────────────────────────────
    def get_adapters(self, vt_id: str) -> dict[str, BaseInferenceAdapter]:
        """차종 ID에 해당하는 어댑터 맵 {tool_id: adapter} 반환."""
        return dict(self._adapters.get(vt_id, {}))

    def is_loaded(self, vt_id: str) -> bool:
        return vt_id in self._adapters

    # ── 특정 차종 재로드 (설정 변경 후) ────────────
    def reload_vehicle_type(self, vt: "VehicleType") -> None:
        """
        차종 설정이 변경된 후 해당 차종의 어댑터만 재로드한다.
        메인 스레드에서 호출하면 블로킹되므로 파이프라인 정지 후 호출할 것.
        """
        # 기존 어댑터 언로드
        for adapter in self._adapters.get(vt.id, {}).values():
            adapter.unload()

        from app.camera.manager import CameraRepository
        vt_adapters: dict[str, BaseInferenceAdapter] = {}
        px_mm_list: list[float] = [c.px_per_mm for c in CameraRepository.instance().all]

        for tool_dict in vt.tools:
            try:
                tool = InspectionTool(**tool_dict)
            except Exception as e:
                logger.warning(f"툴 파싱 오류 [{vt.name}]: {e}")
                continue

            cam_idx   = tool.camera_index
            cam_px_mm = (px_mm_list[cam_idx]
                         if cam_idx < len(px_mm_list) else 1.0)

            inf_cfg = InferenceConfig(
                engine=tool.engine,
                model_path=tool.model_path,
                confidence_threshold=tool.confidence_threshold,
                iou_threshold=tool.iou_threshold,
                device=tool.device,
                roi=list(tool.roi),
                ok_classes=list(tool.ok_classes),
                px_per_mm=cam_px_mm,
            )
            adapter = create_adapter(inf_cfg, cam_idx)
            if adapter.load():
                vt_adapters[tool.id] = adapter

        self._adapters[vt.id] = vt_adapters
        logger.info(f"어댑터 재로드: [{vt.name}] {len(vt_adapters)}개")

    # ── 전체 언로드 (종료 시) ─────────────────────
    def unload_all(self) -> None:
        for vt_adapters in self._adapters.values():
            for adapter in vt_adapters.values():
                adapter.unload()
        self._adapters.clear()
        logger.info("모든 어댑터 언로드 완료")
