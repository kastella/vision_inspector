"""
tests/test_filename_template.py
결과 파일명 템플릿 — 렌더링 + 역파싱 테스트.

이력 조회의 '파일시스템 모드'는 저장된 파일명을 되읽어 차대번호·시각·결과를
복원한다. 따라서 **렌더 → 역파싱 라운드트립**이 깨지면 이력이 안 보인다.
"""
from __future__ import annotations
from datetime import datetime
from types import SimpleNamespace

from app.core.filename_template import (
    render_filename, parse_filename, build_token_dict, sanitize, humanize_ts,
)

DEFAULT_PATTERN = "{vehicle_id}_{ts}_{options}_{result}"


def make_frame(*, vehicle_data=None, result="OK", recipe="door",
               seq=1, ts=None, ocr_text=None):
    """판정이 끝난 InspectionFrame 을 흉내내는 최소 객체."""
    ocr = [SimpleNamespace(text=ocr_text)] if ocr_text else []
    return SimpleNamespace(
        vehicle_data=vehicle_data,
        all_ocr_items=ocr,
        final_result=result,
        recipe_name=recipe,
        sequence_no=seq,
        timestamp=ts or datetime(2026, 4, 11, 9, 31, 25),
    )


# ─────────────────────────────────────────────────────────────
# 토큰 생성
# ─────────────────────────────────────────────────────────────
def test_tokens_use_frame_timestamp():
    tokens = build_token_dict(make_frame())
    assert tokens["ts"] == "20260411_093125"
    assert tokens["date"] == "20260411"
    assert tokens["time"] == "093125"
    assert (tokens["yyyy"], tokens["mm"], tokens["dd"]) == ("2026", "04", "11")


def test_vehicle_id_falls_back_to_ocr_then_unknown():
    # vehicle_data 우선
    assert build_token_dict(make_frame(vehicle_data={"id": "A1"}))["vehicle_id"] == "A1"
    # 없으면 OCR 텍스트
    assert build_token_dict(make_frame(ocr_text="B2"))["vehicle_id"] == "B2"
    # 둘 다 없으면 unknown
    assert build_token_dict(make_frame())["vehicle_id"] == "unknown"


def test_options_join_specs_with_comma():
    frame = make_frame(vehicle_data={"id": "A1", "specs": {"alc_code": "KA01B", "219": "Y"}})
    tokens = build_token_dict(frame, option_keys=["alc_code", "219"])
    assert tokens["options"] == "KA01B,Y"


# ─────────────────────────────────────────────────────────────
# 렌더링
# ─────────────────────────────────────────────────────────────
def test_render_replaces_tokens_and_appends_extension():
    name = render_filename("{vehicle_id}_{ts}_{result}", make_frame(vehicle_data={"id": "A1"}))
    assert name == "A1_20260411_093125_OK.jpg"


def test_render_honors_custom_extension():
    name = render_filename("{result}", make_frame(), ext="png")
    assert name.endswith(".png")


def test_sanitize_removes_filesystem_forbidden_chars():
    assert "/" not in sanitize("a/b")
    assert ":" not in sanitize("a:b")
    assert sanitize("") == "file"


# ─────────────────────────────────────────────────────────────
# 라운드트립 — 렌더한 파일명은 같은 패턴으로 되읽을 수 있어야 한다
# ─────────────────────────────────────────────────────────────
def test_roundtrip_with_options_present():
    # Arrange
    frame = make_frame(vehicle_data={"id": "A1B2C3", "specs": {"alc_code": "KA01B"}})

    # Act
    name = render_filename(DEFAULT_PATTERN, frame, option_keys=["alc_code"])
    got = parse_filename(DEFAULT_PATTERN, name)

    # Assert
    assert got is not None, f"역파싱 실패: {name}"
    assert got["vehicle_id"] == "A1B2C3"
    assert got["ts"] == "20260411_093125"
    assert got["options"] == "KA01B"
    assert got["result"] == "OK"


def test_roundtrip_when_options_is_empty():
    """★ 회귀 방지: {options} 가 비면 sanitize 가 '__' 를 '_' 로 합쳐
    같은 패턴으로 되읽지 못하던 버그가 있었다 (기본 설정이 이 경우에 해당)."""
    # Arrange: option_keys 미설정 → options 토큰이 빈 문자열
    frame = make_frame(vehicle_data={"id": "A1B2C3"})

    # Act
    name = render_filename(DEFAULT_PATTERN, frame, option_keys=[])
    got = parse_filename(DEFAULT_PATTERN, name)

    # Assert
    assert got is not None, f"역파싱 실패: {name}"
    assert got["vehicle_id"] == "A1B2C3"
    assert got["ts"] == "20260411_093125"
    assert got["result"] == "OK"


def test_roundtrip_ng_result():
    frame = make_frame(vehicle_data={"id": "Z9"}, result="NG")
    name = render_filename(DEFAULT_PATTERN, frame, option_keys=[])
    got = parse_filename(DEFAULT_PATTERN, name)
    assert got is not None and got["result"] == "NG"


def test_parse_returns_none_for_unmatched_filename():
    assert parse_filename(DEFAULT_PATTERN, "완전히_다른_이름.txt") is None


# ─────────────────────────────────────────────────────────────
# 표시용 변환
# ─────────────────────────────────────────────────────────────
def test_humanize_ts_formats_known_lengths():
    assert humanize_ts("20260411_093125") == "2026-04-11 09:31:25"
    assert humanize_ts("20260411") == "2026-04-11"
    assert humanize_ts("093125") == "09:31:25"
    assert humanize_ts("") == ""
