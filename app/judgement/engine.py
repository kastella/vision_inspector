"""
app/judgement/engine.py

★ 판정 엔진 ★
InspectionFrame(공통 인터페이스)을 받아 OK/NG를 최종 결정한다.
Cognex 결과든 OpenCV 결과든 이 엔진은 신경 쓰지 않는다.
"""
from __future__ import annotations
import json
import logging
from pathlib import Path
from app.core.inspection_result import (
    InspectionFrame, JudgeResult
)
from app.core.recipe import Recipe

logger = logging.getLogger(__name__)

# 차량 DB 캐시: {경로: (mtime, {vehicle_id: data})}
# JudgementEngine 은 차종 전환 때마다 재생성되므로, 파일이 바뀌지 않았으면
# 디스크 재읽기를 건너뛴다.
_vehicle_db_cache: dict[str, tuple[float, dict]] = {}


def _read_vehicle_db(path: Path) -> dict:
    """vehicle_db.json 을 읽어 {id: data} 로 인덱싱한다. mtime 기반 캐시.

    경로가 빈 문자열이거나 디렉터리이면(설정 미입력 등) 조용히 빈 dict 를 반환한다.
    """
    if not path.is_file():   # 존재하지 않거나 파일이 아니면(예: 빈 경로 → '.') 비교 스킵
        return {}
    mtime = path.stat().st_mtime
    key = str(path)
    cached = _vehicle_db_cache.get(key)
    if cached is not None and cached[0] == mtime:
        return dict(cached[1])  # 공유 mutable 방지: 얕은 복사 반환
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    indexed = {str(v.get("id", i)): v for i, v in enumerate(raw)}
    _vehicle_db_cache[key] = (mtime, indexed)
    logger.info(f"차량 DB 로드: {len(indexed)}건 ({path.name})")
    return dict(indexed)


class JudgementEngine:
    """
    InspectionFrame → 최종 OK/NG 판정

    판정 순서:
      1. SPC 변수 공차 체크
      2. 필수 부품 누락 검사
      3. OCR → 차량 DB 비교
      4. 카메라별 부분 결과 종합
    """

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe
        self._vehicle_db: dict = {}
        self._load_vehicle_db()

    def _load_vehicle_db(self) -> None:
        path = Path(self.recipe.judgement.vehicle_db_path)
        self._vehicle_db = _read_vehicle_db(path)

    def reload_vehicle_db(self) -> None:
        # 캐시를 무효화해 다음 로드에서 강제로 디스크를 다시 읽는다.
        _vehicle_db_cache.pop(str(Path(self.recipe.judgement.vehicle_db_path)), None)
        self._vehicle_db = {}
        self._load_vehicle_db()

    # ─────────────────────────────────────────
    # 메인 판정 진입점
    # ─────────────────────────────────────────
    def judge(self, frame: InspectionFrame) -> InspectionFrame:
        """
        frame.collect() 호출 후 이 메서드를 호출한다.
        frame.final_result, frame.ng_reasons 를 채워서 반환한다.
        """
        frame.ng_reasons = []

        # 1. SPC 변수 공차 체크
        self._check_spc(frame)

        # 2. 필수 부품 누락 검사
        self._check_missing(frame)

        # 3. OCR → 차량 DB 비교
        self._check_vehicle_db(frame)

        # 4. 차종 사양 클래스 / OK 클래스 검사
        self._check_class_judgement(frame)

        # 5. 카메라별 부분 NG 종합
        self._collect_camera_ng(frame)

        # 5. 최종 결과 결정
        frame.final_result = (
            JudgeResult.OK if not frame.ng_reasons else JudgeResult.NG
        )

        if frame.final_result == JudgeResult.NG:
            logger.warning(
                f"[NG] seq={frame.sequence_no} "
                f"reasons={frame.ng_reasons}"
            )

        return frame

    # ─────────────────────────────────────────
    # 1. SPC 공차 체크
    # ─────────────────────────────────────────
    def _check_spc(self, frame: InspectionFrame) -> None:
        """
        all_spc_variables 의 모든 SpcVariable을 공차와 비교.
        Cognex 캘리퍼 결과든 OpenCV 결과든 동일하게 처리.
        """
        for var in frame.all_spc_variables:
            if not var.in_tolerance:
                reason = (
                    f"[SPC-{var.id}] {var.name} "
                    f"{var.value_mm:.3f}mm "
                    f"(기준 {var.nominal_mm}±{var.upper_tol}/{var.lower_tol})"
                )
                frame.ng_reasons.append(reason)

    # ─────────────────────────────────────────
    # 2. 필수 부품 누락 검사
    # ─────────────────────────────────────────
    def _check_missing(self, frame: InspectionFrame) -> None:
        required = self.recipe.judgement.required_classes
        if not required:
            return
        detected_names = {d.class_name for d in frame.all_detections}
        for cls_name in required:
            if cls_name not in detected_names:
                frame.ng_reasons.append(f"[누락] '{cls_name}' 미검출")

    # ─────────────────────────────────────────
    # 3. OCR → 차량 DB 비교
    # ─────────────────────────────────────────
    def _check_vehicle_db(self, frame: InspectionFrame) -> None:
        if not self.recipe.ocr.compare_vehicle_db:
            return
        if not self._vehicle_db:  # DB 파일이 없거나 비어있으면 비교 스킵
            return

        for ocr_item in frame.all_ocr_items:
            text = ocr_item.text.strip()
            vehicle = self._vehicle_db.get(text)

            if vehicle is None:
                ocr_item.vehicle_db_match = False
                frame.ng_reasons.append(
                    f"[OCR] '{text}' 차량 DB 미등록"
                )
            else:
                ocr_item.vehicle_db_match = True
                ocr_item.vehicle_data = vehicle
                frame.vehicle_data = vehicle
                # 차량 DB의 추가 검증 (예: 차종별 공차 재검증)
                self._validate_against_vehicle(frame, vehicle)

    def _validate_against_vehicle(
        self, frame: InspectionFrame, vehicle: dict
    ) -> None:
        """
        차량 데이터에 측정 기준값이 있으면 SPC 변수를 재검증.
        vehicle_db에 "measurements": {"M1": 48.0, ...} 가 있을 때 활용.
        """
        vehicle_measurements = vehicle.get("measurements", {})
        for var in frame.all_spc_variables:
            if var.id in vehicle_measurements:
                vehicle_nominal = vehicle_measurements[var.id]
                # 차량별 기준값으로 오버라이드 검증
                upper = vehicle_nominal + var.upper_tol
                lower = vehicle_nominal - var.lower_tol
                if not (lower <= var.value_mm <= upper):
                    frame.ng_reasons.append(
                        f"[차량DB-{var.id}] {var.name} "
                        f"{var.value_mm:.3f}mm "
                        f"(차량기준 {vehicle_nominal}±{var.upper_tol})"
                    )

    # ─────────────────────────────────────────
    # 4. 차종 사양 클래스 / OK 클래스 판정
    # ─────────────────────────────────────────
    def _check_class_judgement(self, frame: InspectionFrame) -> None:
        """
        툴별 클래스 판정 (두 가지 우선순위):

        ① spec_key 매칭 — 차종 사양 기대 클래스가 검출됐는지 확인
        ② ok_classes 고정 목록 — 검출 클래스가 목록 안에 있는지 확인
        """
        from app.core.vehicle_type import VehicleContext
        ctx = VehicleContext.instance()

        # 추론 판정이 적용되지 않는 엔진 목록
        _NON_INFERENCE = {"none", "ocr", ""}

        for cf in frame.camera_frames:
            # 이 카메라에 속한 툴들 (클래스 판정 대상만)
            cam_tools = [t for t in self.recipe.tools
                         if t.camera_index == cf.camera_index
                         and t.engine not in _NON_INFERENCE]
            if not cam_tools:
                continue

            for tool in cam_tools:
                # 이 툴의 detection 결과만 필터
                tool_dets = [d for d in cf.detections if d.tool_id == tool.id]
                detected_set = {d.class_name for d in tool_dets}
                best = (max(tool_dets, key=lambda d: d.confidence)
                        if tool_dets else None)
                detected_cls = best.class_name if best else None

                label = f"{cf.camera_label}/{tool.name}"

                # ① spec_key → 차종 사양 기대 클래스
                expected = ctx.expected_class_for_tool(tool.spec_key)
                if expected:
                    if expected not in detected_set:
                        frame.ng_reasons.append(
                            f"[{label}] 기대 클래스 '{expected}' 미검출"
                            + (f" (검출: {detected_cls})" if detected_cls else "")
                        )
                    continue  # spec 있으면 ok_classes 스킵

                # ② ok_classes 고정 목록
                ok_cls = set(tool.ok_classes)
                if ok_cls:
                    if detected_cls not in ok_cls:
                        frame.ng_reasons.append(
                            f"[{label}] NG 클래스 검출"
                            + (f": '{detected_cls}'" if detected_cls else " (미검출)")
                        )

    # ─────────────────────────────────────────
    # 5. 카메라별 NG 수집
    # ─────────────────────────────────────────
    def _collect_camera_ng(self, frame: InspectionFrame) -> None:
        for cf in frame.camera_frames:
            for reason in cf.ng_reasons:
                if reason not in frame.ng_reasons:
                    frame.ng_reasons.append(
                        f"[{cf.camera_label}] {reason}"
                    )
