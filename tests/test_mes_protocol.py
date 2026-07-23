"""
tests/test_mes_protocol.py
SDOP ↔ VISION 바이너리 프로토콜 테스트.

바이너리 프로토콜은 오프셋 하나만 틀려도 조용히 깨지므로,
**라운드트립 검증**(build → parse → 원래 값과 같은가)이 가장 효과적이다.
하드웨어·네트워크 없이 순수 바이트만 다루므로 테스트하기 쉽다.
"""
from __future__ import annotations
import struct

from app.mes.protocol import (
    HEADER_SIZE, Header, MsgId,
    parse_header, parse_vs06, parse_vs08, parse_vs09,
    parse_vs03, parse_vs04, parse_vs15,
    build_vs99, build_vs09, build_vs03, build_vs04,
    build_vs08_payload, build_vs15, build_vs16,
    VS08_PAYLOAD_LEN, VS03_PAYLOAD_LEN, VS15_HEAD_LEN,
)


# ─────────────────────────────────────────────────────────────
# 헤더
# ─────────────────────────────────────────────────────────────
def test_header_pack_unpack_roundtrip():
    # Arrange
    original = Header(length=100, msg_id="VS08", blk_size=78, blk_count=1)

    # Act
    restored = Header.unpack(original.pack())

    # Assert
    assert restored.length == 100
    assert restored.msg_id == "VS08"
    assert restored.blk_size == 78
    assert restored.blk_count == 1


def test_header_size_is_22_bytes():
    # 프로토콜 명세상 헤더는 정확히 22바이트여야 한다
    assert HEADER_SIZE == 22
    assert len(Header(length=0, msg_id="VS99", blk_size=0, blk_count=0).pack()) == 22


def test_parse_header_returns_none_when_too_short():
    assert parse_header(b"\x00" * (HEADER_SIZE - 1)) is None


def test_built_packet_length_field_includes_header():
    # Arrange / Act: payload 없는 VS99
    packet = build_vs99()
    hdr = parse_header(packet)

    # Assert: length 는 헤더+payload 전체 길이
    assert hdr.msg_id == MsgId.VS99
    assert hdr.length == len(packet)


# ─────────────────────────────────────────────────────────────
# VS08 — 서열정보 (5839바이트 고정)
# ─────────────────────────────────────────────────────────────
def test_vs08_payload_is_fixed_length():
    payload = build_vs08_payload("BODY123", "0012", "OPT", "IC1", "EC1", [], [])
    assert len(payload) == VS08_PAYLOAD_LEN == 5839


def test_vs08_roundtrip_preserves_all_fields():
    # Arrange
    p_codes = ["p500", "p501", "p502"]
    q_codes = ["q000", "q001"]

    # Act
    payload = build_vs08_payload(
        body_number="BODY123", commit="0012", options="OPT-A",
        int_color="IC1", ext_color="EC1",
        p_codes=p_codes, q_codes=q_codes,
    )
    got = parse_vs08(payload)

    # Assert
    assert got["body_number"] == "BODY123"
    assert got["commit"] == "0012"
    assert got["options"] == "OPT-A"
    assert got["int_color"] == "IC1"
    assert got["ext_color"] == "EC1"
    assert got["p_codes"] == p_codes
    assert got["q_codes"] == q_codes


def test_vs08_truncated_payload_reports_error():
    got = parse_vs08(b"\x00" * 100)
    assert "error" in got


# ─────────────────────────────────────────────────────────────
# VS09 — 서열 요청
# ─────────────────────────────────────────────────────────────
def test_vs09_roundtrip():
    # Arrange / Act
    packet = build_vs09(commit="0042", suffix="1")
    got = parse_vs09(packet[HEADER_SIZE:])

    # Assert
    assert got["commit"] == "0042"
    assert got["suffix"] == "1"


# ─────────────────────────────────────────────────────────────
# VS03 / VS04 — 판단결과 전송·응답
# ─────────────────────────────────────────────────────────────
def test_vs03_roundtrip():
    # Arrange / Act
    packet = build_vs03(body_number="BD0001", judgement="OK",
                        vision_code="001", timestamp="20260626120000")
    payload = packet[HEADER_SIZE:]
    got = parse_vs03(payload)

    # Assert
    assert len(payload) == VS03_PAYLOAD_LEN == 32
    assert got["body_number"] == "BD0001"
    assert got["judgement"] == "OK"
    assert got["vision_code"] == "001"
    assert got["timestamp"] == "20260626120000"


def test_vs03_fills_timestamp_when_omitted():
    packet = build_vs03("BD1", "NG", "002")
    got = parse_vs03(packet[HEADER_SIZE:])
    # YYYYMMDDhhmmss = 14자리 숫자
    assert len(got["timestamp"]) == 14 and got["timestamp"].isdigit()


def test_vs04_roundtrip():
    packet = build_vs04(body_number="BD0002", vision_code="003",
                        timestamp="20260626123456")
    got = parse_vs04(packet[HEADER_SIZE:])
    assert got["body_number"] == "BD0002"
    assert got["vision_code"] == "003"
    assert got["timestamp"] == "20260626123456"


def test_vs03_truncated_payload_reports_error():
    assert "error" in parse_vs03(b"\x00" * 10)


# ─────────────────────────────────────────────────────────────
# VS15 / VS16 — 판정 후 이미지 전송
# ─────────────────────────────────────────────────────────────
def test_vs15_roundtrip_preserves_header_fields_and_image():
    # Arrange: 이미지 바이트에 널·공백이 섞여 있어도 온전해야 한다
    image = bytes([0, 1, 2, 255, 32, 0, 77])

    # Act
    packet = build_vs15(filename="cam0_OK.jpg", vision_code="A03",
                        item_code="01", ok_ng="OK", body_number="BD0003",
                        image_data=image)
    got = parse_vs15(packet[HEADER_SIZE:])

    # Assert
    assert got["filename"] == "cam0_OK.jpg"
    assert got["vision_code"] == "A03"
    assert got["item_code"] == "01"
    assert got["ok_ng"] == "OK"
    assert got["body_number"] == "BD0003"
    assert got["image_data"] == image
    assert got["image_size"] == len(image)


def test_vs16_uses_same_layout_as_vs15():
    image = b"\x01\x02"
    packet = build_vs16("f.jpg", "A03", "01", "NG", "BD9", image)
    assert parse_header(packet).msg_id == MsgId.VS16
    assert parse_vs15(packet[HEADER_SIZE:])["image_data"] == image


def test_vs15_truncated_payload_reports_error():
    assert "error" in parse_vs15(b"\x00" * (VS15_HEAD_LEN - 1))


# ─────────────────────────────────────────────────────────────
# VS06 — 이미지 응답 (파일명 + 4바이트 리틀엔디안 패킷 크기)
#
# ★ 회귀 방지: 크기 필드에 널바이트가 포함되는 값(대부분의 실제 크기)에서
#   파싱이 0을 돌려주던 버그가 있었다. 시뮬레이터가 보내는 포맷과 동일하게 검증한다.
# ─────────────────────────────────────────────────────────────
def _vs06_payload(filename: str, size: int) -> bytes:
    """시뮬레이터(_send_vs06)와 동일한 전문 구성."""
    return filename.encode("ascii") + b"\x00" + struct.pack("<I", size)


def test_vs06_parses_filename_and_size():
    got = parse_vs06(_vs06_payload("test.jpg", 123456))
    assert got["filename"] == "test.jpg"
    assert got["packet_size"] == 123456


def test_vs06_size_with_embedded_null_bytes():
    # 1000 = e8 03 00 00 / 65536 = 00 00 01 00 — 널이 섞인 대표 케이스
    for size in (0, 1000, 65536, 300000, 16_777_215):
        got = parse_vs06(_vs06_payload("img.png", size))
        assert got["packet_size"] == size, f"size={size} 파싱 실패"
        assert got["filename"] == "img.png"


def test_vs06_without_size_field_is_zero():
    # 파일명만 오고 크기 필드가 없으면 0
    got = parse_vs06(b"only_name.jpg\x00")
    assert got["filename"] == "only_name.jpg"
    assert got["packet_size"] == 0


# ─────────────────────────────────────────────────────────────
# 필드 길이 초과 시 잘림 (버퍼 오버런 방지)
# ─────────────────────────────────────────────────────────────
def test_overlong_fields_are_truncated_not_overflowed():
    # Arrange: 규격보다 긴 값들
    packet = build_vs03(body_number="X" * 50, judgement="TOOLONG",
                        vision_code="ABCDEF", timestamp="9" * 30)

    # Assert: payload 는 규격 길이를 넘지 않는다
    assert len(packet[HEADER_SIZE:]) == VS03_PAYLOAD_LEN
