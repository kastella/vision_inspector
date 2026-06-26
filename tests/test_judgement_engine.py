"""
tests/test_judgement_engine.py
판정 엔진(JudgementEngine) 순수 로직 단위 테스트.

이 파일은 '테스트가 어떻게 생겼는지' 보여주는 학습용 레퍼런스이기도 하다.
지키는 원칙:
  • AAA 패턴 — Arrange(준비) / Act(실행) / Assert(검증) 3단 구성
  • 이름이 곧 명세 — 테스트 함수명만 읽어도 무엇을 보장하는지 안다
  • 빌더 헬퍼 — 매 테스트마다 반복되는 객체 생성을 함수로 추출(DRY)

판정 엔진은 UI·카메라·모델 없이 순수 데이터만 다루므로 테스트하기 가장 쉽다.
(그래서 안전망을 여기서부터 까는 게 가장 효율적이다.)
"""
from __future__ import annotations
import json
from pathlib import Path

from app.judgement.engine import JudgementEngine, _read_vehicle_db
from app.core.recipe import Recipe, JudgementConfig, OcrConfig, InspectionTool
from app.core.inspection_result import (
    InspectionFrame, CameraFrame, SpcVariable, DetectionItem, OcrItem,
    JudgeResult,
)


# ─────────────────────────────────────────────────────────────
# 빌더 헬퍼 — 테스트 가독성을 위해 최소 인자만 받아 객체를 만든다
# ─────────────────────────────────────────────────────────────
def make_recipe(
    *,
    required_classes: list[str] | None = None,
    compare_vehicle_db: bool = False,
    vehicle_db_path: str = "",
    tools: list[InspectionTool] | None = None,
) -> Recipe:
    """판정에 필요한 설정만 채운 최소 레시피."""
    return Recipe(
        name="test",
        tools=tools or [],
        ocr=OcrConfig(compare_vehicle_db=compare_vehicle_db),
        judgement=JudgementConfig(
            required_classes=required_classes or [],
            vehicle_db_path=vehicle_db_path,
        ),
    )


def make_spc(value_mm: float, nominal_mm: float = 50.0,
             tol: float = 1.0, var_id: str = "M1") -> SpcVariable:
    """공차 ±tol 인 SPC 변수."""
    return SpcVariable(
        id=var_id, name="폭", value_mm=value_mm,
        nominal_mm=nominal_mm, upper_tol=tol, lower_tol=tol,
    )


def frame_with(*, spc=None, detections=None, ocr=None,
               camera_frames=None) -> InspectionFrame:
    """집계(collect)까지 끝낸, 판정 직전 상태의 프레임."""
    cf = CameraFrame(
        camera_index=0, camera_label="CAM0",
        detections=detections or [],
        spc_variables=spc or [],
        ocr_items=ocr or [],
    )
    frame = InspectionFrame(
        recipe_name="test",
        camera_frames=camera_frames if camera_frames is not None else [cf],
    )
    frame.collect()  # 카메라 프레임 → all_* 집계 (판정 엔진의 전제조건)
    return frame


# ─────────────────────────────────────────────────────────────
# 1. SPC 공차 체크
# ─────────────────────────────────────────────────────────────
def test_spc_within_tolerance_passes():
    # Arrange: 기준 50 ±1 안에 들어오는 측정값
    engine = JudgementEngine(make_recipe())
    frame = frame_with(spc=[make_spc(value_mm=50.4)])

    # Act
    result = engine.judge(frame)

    # Assert
    assert result.final_result == JudgeResult.OK
    assert result.ng_reasons == []


def test_spc_outside_tolerance_fails_with_reason():
    # Arrange: 기준 50 ±1 을 벗어난 측정값(52.0)
    engine = JudgementEngine(make_recipe())
    frame = frame_with(spc=[make_spc(value_mm=52.0)])

    # Act
    result = engine.judge(frame)

    # Assert
    assert result.final_result == JudgeResult.NG
    assert len(result.ng_reasons) == 1
    assert "SPC-M1" in result.ng_reasons[0]


# ─────────────────────────────────────────────────────────────
# 2. 필수 부품 누락 검사
# ─────────────────────────────────────────────────────────────
def test_required_class_present_passes():
    # Arrange: 'bolt' 가 필수이고 실제로 검출됨
    engine = JudgementEngine(make_recipe(required_classes=["bolt"]))
    det = DetectionItem(class_id=0, class_name="bolt",
                        confidence=0.9, bbox_px=[0, 0, 1, 1])
    frame = frame_with(detections=[det])

    # Act / Assert
    assert engine.judge(frame).final_result == JudgeResult.OK


def test_required_class_missing_fails():
    # Arrange: 'bolt' 가 필수인데 아무것도 검출되지 않음
    engine = JudgementEngine(make_recipe(required_classes=["bolt"]))
    frame = frame_with(detections=[])

    # Act
    result = engine.judge(frame)

    # Assert
    assert result.final_result == JudgeResult.NG
    assert "누락" in result.ng_reasons[0]
    assert "bolt" in result.ng_reasons[0]


# ─────────────────────────────────────────────────────────────
# 3. OCR → 차량 DB 비교  (실제 파일 I/O 를 tmp_path 로 격리)
# ─────────────────────────────────────────────────────────────
def _write_db(tmp_path: Path, rows: list[dict]) -> str:
    db = tmp_path / "vehicles.json"
    db.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return str(db)


def test_vehicle_db_comparison_skipped_when_disabled(tmp_path):
    # Arrange: compare_vehicle_db=False → 비교 자체를 하지 않음
    db_path = _write_db(tmp_path, [{"id": "A1"}])
    engine = JudgementEngine(make_recipe(
        compare_vehicle_db=False, vehicle_db_path=db_path))
    frame = frame_with(ocr=[OcrItem(text="UNKNOWN", confidence=0.9)])

    # Act / Assert: 등록 안 된 텍스트여도 NG 가 아님
    assert engine.judge(frame).final_result == JudgeResult.OK


def test_ocr_text_not_in_db_fails(tmp_path):
    # Arrange: DB 에 'A1' 만 있는데 OCR 은 'ZZ' 를 읽음
    db_path = _write_db(tmp_path, [{"id": "A1"}])
    engine = JudgementEngine(make_recipe(
        compare_vehicle_db=True, vehicle_db_path=db_path))
    frame = frame_with(ocr=[OcrItem(text="ZZ", confidence=0.9)])

    # Act
    result = engine.judge(frame)

    # Assert
    assert result.final_result == JudgeResult.NG
    assert "미등록" in result.ng_reasons[0]


def test_ocr_text_in_db_matches_and_attaches_vehicle_data(tmp_path):
    # Arrange: DB 의 'A1' 을 OCR 이 정확히 읽음
    db_path = _write_db(tmp_path, [{"id": "A1", "model": "SONATA"}])
    engine = JudgementEngine(make_recipe(
        compare_vehicle_db=True, vehicle_db_path=db_path))
    ocr_item = OcrItem(text="A1", confidence=0.9)
    frame = frame_with(ocr=[ocr_item])

    # Act
    result = engine.judge(frame)

    # Assert: OK + 매칭 정보가 결과에 붙는다
    assert result.final_result == JudgeResult.OK
    assert ocr_item.vehicle_db_match is True
    assert result.vehicle_data == {"id": "A1", "model": "SONATA"}


def test_vehicle_measurements_override_tolerance(tmp_path):
    # Arrange: 차량별 기준값(measurements)으로 SPC 를 재검증.
    #          M1 차량기준 60 ±1 인데 측정값 50 → 차량기준 위반.
    db_path = _write_db(tmp_path, [
        {"id": "A1", "measurements": {"M1": 60.0}},
    ])
    engine = JudgementEngine(make_recipe(
        compare_vehicle_db=True, vehicle_db_path=db_path))
    frame = frame_with(
        ocr=[OcrItem(text="A1", confidence=0.9)],
        spc=[make_spc(value_mm=50.0, nominal_mm=50.0)],  # 레시피 기준엔 OK
    )

    # Act
    result = engine.judge(frame)

    # Assert: 레시피 기준으론 통과지만 차량 DB 기준에서 NG
    assert result.final_result == JudgeResult.NG
    assert any("차량DB-M1" in r for r in result.ng_reasons)


# ─────────────────────────────────────────────────────────────
# 4. 카메라별 부분 NG 종합
# ─────────────────────────────────────────────────────────────
def test_camera_level_ng_reason_is_propagated_with_label():
    # Arrange: 카메라 프레임이 자체 ng_reason 을 들고 있음
    engine = JudgementEngine(make_recipe())
    cf = CameraFrame(camera_index=1, camera_label="CAM1",
                     ng_reasons=["에지 검출 실패"])
    frame = InspectionFrame(recipe_name="test", camera_frames=[cf])
    frame.collect()

    # Act
    result = engine.judge(frame)

    # Assert: 카메라 라벨이 접두로 붙어 전체 NG 로 올라온다
    assert result.final_result == JudgeResult.NG
    assert "[CAM1] 에지 검출 실패" in result.ng_reasons


# ─────────────────────────────────────────────────────────────
# 5. 차량 DB 캐시 (_read_vehicle_db) — mtime 기반
# ─────────────────────────────────────────────────────────────
def test_read_vehicle_db_returns_independent_copies(tmp_path):
    # Arrange
    db_path = Path(_write_db(tmp_path, [{"id": "A1"}, {"id": "A2"}]))

    # Act: 같은 파일을 두 번 읽는다
    first = _read_vehicle_db(db_path)
    second = _read_vehicle_db(db_path)

    # Assert: 내용은 같지만 객체는 분리 (캐시 mutation 사고 방지)
    assert first == second
    assert first is not second
    assert set(first.keys()) == {"A1", "A2"}


def test_read_vehicle_db_missing_file_returns_empty():
    # Arrange / Act: 존재하지 않는 경로
    result = _read_vehicle_db(Path("/nonexistent/vehicles.json"))

    # Assert
    assert result == {}


# ─────────────────────────────────────────────────────────────
# 6. 통합 — 여러 위반이 동시에 쌓이는 경우
# ─────────────────────────────────────────────────────────────
def test_multiple_violations_accumulate():
    # Arrange: SPC 위반 + 필수 부품 누락 동시 발생
    engine = JudgementEngine(make_recipe(required_classes=["bolt"]))
    frame = frame_with(spc=[make_spc(value_mm=99.0)], detections=[])

    # Act
    result = engine.judge(frame)

    # Assert: 두 가지 사유가 모두 기록된다
    assert result.final_result == JudgeResult.NG
    assert len(result.ng_reasons) == 2
