"""
app/core/vehicle_type.py
차종 정의 — 카메라 플래그·툴·측정·판정 설정을 포함 (카메라 하드웨어는 CameraRepository)
"""
from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import TYPE_CHECKING
from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)

from app.core.config import CONFIGS_DIR

if TYPE_CHECKING:
    from app.core.recipe import Recipe

_VEHICLE_TYPES_FILE = CONFIGS_DIR / "vehicle_types.json"


@dataclass
class VehicleType:
    # ── 차종 식별 ─────────────────────────────────
    id:         str = ""
    name:       str = ""           # 표시 이름 (예: "그랜저 IG 2.5")
    vin_prefix: str = ""           # VIN 앞자리 패턴 — 자동 매칭용
    description: str = ""

    # ── 검사 사양 (차종별 기대값) ──────────────────
    specs: dict = field(default_factory=dict)   # {spec_key: expected_value}

    # ── 카메라별 사용 플래그 (하드웨어는 CameraRepository 공유) ──
    # [{camera_index, enabled, use_inference, use_measurement, use_ocr}]
    camera_flags: list = field(default_factory=list)

    # ── 검사 툴 (구 Recipe.tools → list[InspectionTool as dict]) ────────
    tools:        list = field(default_factory=list)
    # ── 측정 항목 (구 Recipe.measurements → list[MeasurementItem as dict])
    measurements: list = field(default_factory=list)
    # ── OCR 설정 (구 Recipe.ocr → OcrConfig as dict) ─────────────────
    ocr:          dict = field(default_factory=dict)
    # ── 판정 조건 (구 Recipe.judgement → JudgementConfig as dict) ───────
    judgement:    dict = field(default_factory=dict)
    # triggers 는 전역 TriggerRepository 에서 관리 — 여기에 저장하지 않음

    # ─────────────────────────────────────────────
    def matches_vin(self, vin: str) -> bool:
        if not self.vin_prefix or not vin:
            return False
        return vin.upper().startswith(self.vin_prefix.upper())

    # ── Recipe 변환 ───────────────────────────────
    def to_recipe(self) -> "Recipe":
        """검사 파이프라인용 Recipe 객체 생성."""
        from app.core.recipe import (
            Recipe, CameraConfig, InspectionTool,
            MeasurementItem, OcrConfig, JudgementConfig, TriggerItem,
        )
        from app.camera.manager import CameraRepository
        from app.core.trigger_manager import TriggerRepository

        hw_cams = CameraRepository.instance().all
        flags_map = {f.get("camera_index", i): f
                     for i, f in enumerate(self.camera_flags)}

        cameras = []
        for hw in hw_cams:
            flag = flags_map.get(hw.index, {})
            cam = CameraConfig(
                serial=hw.serial,
                label=hw.label,
                exposure_us=hw.exposure_us,
                gain_db=hw.gain_db,
                width=hw.width,
                height=hw.height,
                offset_x=hw.offset_x,
                offset_y=hw.offset_y,
                trigger_mode=hw.trigger_mode,
                focal_length_mm=hw.focal_length_mm,
                sensor_width_mm=hw.sensor_width_mm,
                working_distance_mm=hw.working_distance_mm,
                px_per_mm=hw.px_per_mm,
                enabled=flag.get("enabled", True),
                use_inference=flag.get("use_inference", False),
                use_measurement=flag.get("use_measurement", False),
                use_ocr=flag.get("use_ocr", False),
            )
            cameras.append(cam)

        tools    = [InspectionTool(**t) for t in self.tools]
        meas     = [MeasurementItem(**m) for m in self.measurements]
        ocr      = OcrConfig(**self.ocr) if self.ocr else OcrConfig()
        judge    = JudgementConfig(**self.judgement) if self.judgement else JudgementConfig()
        # 트리거는 전역 TriggerRepository에서 로드
        triggers = [
            TriggerItem(**_filter_fields(t, TriggerItem))
            for t in TriggerRepository.instance().all
        ]

        px_per_mm = [hw.px_per_mm for hw in hw_cams] or [1.0]

        return Recipe(
            name=self.id,
            description=self.description,
            cameras=cameras,
            tools=tools,
            measurements=meas,
            ocr=ocr,
            judgement=judge,
            px_per_mm=px_per_mm,
            triggers=triggers,
        )

    def apply_recipe(self, recipe: "Recipe") -> None:
        """SetupPage 에서 편집된 Recipe 내용을 VehicleType 에 반영."""
        self.description = recipe.description
        # 카메라: 플래그만 저장 (하드웨어는 CameraRepository가 별도 관리)
        self.camera_flags = [
            {
                "camera_index":    i,
                "enabled":         c.enabled,
                "use_inference":   c.use_inference,
                "use_measurement": c.use_measurement,
                "use_ocr":         c.use_ocr,
            }
            for i, c in enumerate(recipe.cameras)
        ]
        self.tools        = [asdict(t) for t in recipe.tools]
        self.measurements = [asdict(m) for m in recipe.measurements]
        self.ocr          = asdict(recipe.ocr)
        self.judgement    = asdict(recipe.judgement)
        # 트리거는 TriggerRepository가 직접 관리 — 여기서 저장하지 않음


class VehicleTypeRepository:
    """차종 목록 JSON 저장/로드 (단일 파일: vehicle_types.json)"""

    def __init__(self):
        self._types: list[VehicleType] = []
        self.load()

    # ── CRUD ─────────────────────────────────────
    @property
    def all(self) -> list[VehicleType]:
        return self._types

    def get(self, vt_id: str) -> VehicleType | None:
        return next((v for v in self._types if v.id == vt_id), None)

    def find_by_vin(self, vin: str) -> VehicleType | None:
        for vt in self._types:
            if vt.matches_vin(vin):
                return vt
        return None

    def add(self, vt: VehicleType):
        if not vt.id:
            vt.id = _slugify(vt.name)
        while any(v.id == vt.id for v in self._types):
            vt.id += "_"
        self._types.append(vt)
        self.save()

    def update(self, vt: VehicleType):
        for i, v in enumerate(self._types):
            if v.id == vt.id:
                self._types[i] = vt
                self.save()
                return

    def remove(self, vt_id: str):
        self._types = [v for v in self._types if v.id != vt_id]
        self.save()

    # ── 영속성 ───────────────────────────────────
    def load(self):
        if not _VEHICLE_TYPES_FILE.exists():
            self._types = []
            migrated = self._migrate_from_toml()
            if migrated:
                logger.info(f"TOML 마이그레이션: {migrated}개 차종 변환 완료")
            return
        try:
            raw = json.loads(_VEHICLE_TYPES_FILE.read_text(encoding="utf-8"))

            # ── 구형 포맷 감지: cameras 키가 있고 camera_flags 가 없는 경우 ──
            from app.camera.manager import CameraRepository
            cam_repo = CameraRepository.instance()
            needs_migration = any(
                "cameras" in item and "camera_flags" not in item
                for item in raw
            )
            if needs_migration:
                _migrate_old_cameras(raw, cam_repo)

            loaded = []
            known = {f.name for f in VehicleType.__dataclass_fields__.values()}
            for item in raw:
                # 구버전 호환: 알 수 없는 필드 제거
                item.pop("recipe_name", None)
                item.pop("tool_models", None)
                item.pop("cameras", None)      # 구형 필드 제거 (CameraRepository 로 이동)
                item.pop("px_per_mm", None)    # 구형 필드 제거 (CameraHardware 로 이동)
                # triggers 필드 마이그레이션: VehicleType → TriggerRepository
                triggers_raw = item.pop("triggers", None)
                clean = {k: v for k, v in item.items() if k in known}
                loaded.append(VehicleType(**clean))
                # triggers.json 없을 때 첫 번째 차종의 트리거로 초기화
                if triggers_raw:
                    from app.core.trigger_manager import TriggerRepository
                    tr = TriggerRepository.instance()
                    from app.core.config import CONFIGS_DIR
                    _tf = CONFIGS_DIR / "triggers.json"
                    if not _tf.exists():
                        tr._triggers = triggers_raw
                        tr.save_all(triggers_raw)
                        logger.info(f"triggers.json 최초 생성 (마이그레이션): {len(triggers_raw)}개")
            self._types = loaded
            # 마이그레이션 후 즉시 새 포맷으로 저장
            if needs_migration:
                self.save()
                logger.info("vehicle_types.json 마이그레이션 완료: 새 포맷으로 저장")
        except Exception as e:
            logger.warning(f"vehicle_types.json 로드 실패: {e}")
            self._types = []

    def _migrate_from_toml(self) -> int:
        """configs/*.toml 레시피를 VehicleType 으로 변환해 목록에 추가.
        이미 같은 ID 가 있으면 건너뜀. 변환 건수를 반환한다."""
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                return 0

        count = 0
        existing_ids = {v.id for v in self._types}

        for toml_path in sorted(CONFIGS_DIR.glob("*.toml")):
            if toml_path.stem == "app":
                continue
            vt_id = toml_path.stem
            if vt_id in existing_ids:
                continue
            try:
                with open(toml_path, "rb") as f:
                    raw = tomllib.load(f)
                # TOML 마이그레이션: 구형 cameras → camera_flags 변환
                old_cams = raw.get("cameras", [])
                camera_flags = []
                if old_cams:
                    from app.camera.manager import CameraRepository
                    CameraRepository.instance().migrate_from_camera_dicts(old_cams)
                    for i, c in enumerate(old_cams):
                        camera_flags.append({
                            "camera_index":    i,
                            "enabled":         c.get("enabled", True),
                            "use_inference":   c.get("use_inference", False),
                            "use_measurement": c.get("use_measurement", False),
                            "use_ocr":         c.get("use_ocr", False),
                        })
                vt = VehicleType(
                    id=vt_id,
                    name=raw.get("name", vt_id),
                    description=raw.get("description", ""),
                    camera_flags=camera_flags,
                    tools=raw.get("tools", []),
                    measurements=raw.get("measurements", []),
                    ocr=raw.get("ocr", {}),
                    judgement=raw.get("judgement", {}),
                    triggers=raw.get("triggers", []),
                )
                self._types.append(vt)
                existing_ids.add(vt_id)
                count += 1
                logger.info(f"TOML 마이그레이션: {toml_path.name} → {vt_id}")
            except Exception as e:
                logger.warning(f"TOML 마이그레이션 실패 {toml_path.name}: {e}")

        if count:
            self.save()
        return count

    def save(self):
        _VEHICLE_TYPES_FILE.parent.mkdir(parents=True, exist_ok=True)
        _VEHICLE_TYPES_FILE.write_text(
            json.dumps([asdict(v) for v in self._types],
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _migrate_old_cameras(raw_items: list[dict], cam_repo) -> None:
    """구형 VehicleType.cameras → cameras.json + camera_flags 변환."""
    # 첫 번째로 cameras가 있는 VT의 하드웨어 설정을 cameras.json으로
    for item in raw_items:
        old_cams = item.get("cameras", [])
        if old_cams:
            cam_repo.migrate_from_camera_dicts(old_cams)
            break
    # 모든 VT의 cameras → camera_flags 변환
    for item in raw_items:
        if "cameras" in item and "camera_flags" not in item:
            flags = []
            for i, c in enumerate(item["cameras"]):
                flags.append({
                    "camera_index":    i,
                    "enabled":         c.get("enabled", True),
                    "use_inference":   c.get("use_inference", False),
                    "use_measurement": c.get("use_measurement", False),
                    "use_ocr":         c.get("use_ocr", False),
                })
            item["camera_flags"] = flags


def _filter_fields(data: dict, dc_class) -> dict:
    """data dict 에서 데이터클래스 필드만 추출 (알 수 없는 키 방어)."""
    known = {f.name for f in dc_class.__dataclass_fields__.values()}
    return {k: v for k, v in data.items() if k in known}


def _slugify(text: str) -> str:
    import re
    s = re.sub(r"[^\w가-힣]", "_", text.strip()).strip("_")
    return s or "vehicle"


# ─────────────────────────────────────────────
# 차량 컨텍스트 싱글턴 (구 app/core/vehicle_context.py)
# ─────────────────────────────────────────────

class VehicleContext(QObject):
    """
    Signals:
        vin_detected(str):    새 차대번호가 확정됐을 때
        specs_ready(dict):    사양 데이터가 로드됐을 때  (외부에서 set_specs 호출)
        context_cleared():    컨텍스트 초기화 시
    """
    vin_detected   = Signal(str)   # vin
    specs_ready    = Signal(dict)  # specs dict
    context_cleared = Signal()

    _instance: "VehicleContext | None" = None

    def __init__(self):
        super().__init__()
        self._vin:          str  = ""
        self._specs:        dict = {}
        self._vehicle_type       = None   # VehicleType | None

    # ── 싱글턴 접근 ──────────────────────────────
    @classmethod
    def instance(cls) -> "VehicleContext":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── 프로퍼티 ─────────────────────────────────
    @property
    def current_vin(self) -> str:
        return self._vin

    @property
    def current_specs(self) -> dict:
        return self._specs

    @property
    def current_vehicle_type(self):
        """현재 활성 VehicleType (없으면 None)"""
        return self._vehicle_type

    def set_vehicle_type(self, vt):
        """VehicleType 설정 — pipeline이 모델 경로를 여기서 읽는다"""
        self._vehicle_type = vt

    def model_path_for_tool(self, tool_id: str) -> str:
        """툴 ID에 해당하는 모델 경로 반환 (없으면 빈 문자열)"""
        vt = self._vehicle_type
        if vt and tool_id:
            return vt.tool_models.get(tool_id) or ""
        return ""

    def expected_class_for_tool(self, tool_spec_key: str) -> str | None:
        """
        툴의 spec_key로 현재 차종 사양에서 기대 클래스명 반환.
        spec_key 또는 사양값이 없으면 None.
        """
        vt = self._vehicle_type
        if not vt or not tool_spec_key:
            return None
        return vt.specs.get(tool_spec_key) or None

    # ── VIN 설정 ─────────────────────────────────
    def set_vin(self, vin: str):
        """
        새 VIN을 설정하고 vin_detected 시그널을 발생시킨다.
        동일 VIN이 반복 감지되면 무시한다 (연속 프레임 중복 방지).
        """
        vin = vin.strip().upper()
        if not vin or vin == self._vin:
            return
        self._vin   = vin
        self._specs = {}          # 이전 사양 초기화
        self.vin_detected.emit(vin)

    # ── 사양 설정 (외부 조회 후 주입) ────────────
    def set_specs(self, specs: dict):
        """
        VIN으로 조회한 사양 데이터를 주입한다.
        specs_ready 시그널을 통해 구독자에게 전달된다.
        """
        self._specs = specs
        self.specs_ready.emit(specs)

    # ── 초기화 ───────────────────────────────────
    def clear(self):
        self._vin          = ""
        self._specs        = {}
        self._vehicle_type = None
        self.context_cleared.emit()
