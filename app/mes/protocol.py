"""
app/mes/protocol.py
SDOP ↔ VISION 바이너리 프로토콜

[ Standard Data Format ]
Header 22 bytes:
  Length          : uint32  (4) — 전체 데이터 길이
  ID              : char[4] (4) — 메시지 ID ("VS08" 등)
  Size of Datablock: uint32 (4) — 단위 데이터 사이즈
  Num of Datablock : uint16 (2) — 단위 데이터 수량
  Spare           : byte[8] (8) — 예약

PORT 6050 (제어):
  VS98  SDOP→VISION  KeepAlive 요청
  VS99  VISION→SDOP  KeepAlive 응답
  VS09  VISION→SDOP  서열전송 요청
  VS08  SDOP→VISION  서열정보
  VS03  VISION→SDOP  판단결과 (body10+judge5+vcode3+ts14 = 32B)
  VS04  SDOP→VISION  판단결과 응답
  VS17  SDOP→VISION  이미지 전송 요청

PORT 6051 (데이터):
  VS06  SDOP→VISION  이미지 응답 (파일명 + 수신 패킷 길이)
  VS15  VISION→SDOP  판정 후 이미지 전송 (filename100+vcode3+icode2+OK/NG2+spare5+body10+image)
  VS16  VISION→SDOP  이미지 재전송 (VS15 동일 포맷)
"""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
from typing import Any

# ─────────────────────────────────────────────
# 헤더 구조체
# ─────────────────────────────────────────────
HEADER_FMT  = "<I4sIH8s"       # little-endian
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 22 bytes

# VS08 서열정보 고정 레이아웃 (총 5839바이트)
# body(10) + commit(4) + opt219(219) + 내장(3) + 외장(3) + P(4000) + Q(1600)
VS08_BODY_LEN   = 10
VS08_COMMIT_LEN = 4              # 바디 직후 시퀀스/커밋 번호
VS08_OPT_LEN    = 219
VS08_ICOLOR_LEN = 3              # 내장컬러
VS08_ECOLOR_LEN = 3              # 외장컬러 (바디컬러)
VS08_PCODE_LEN  = 4000           # P코드 블록 (4바이트 × 1000개)
VS08_QCODE_LEN  = 1600           # Q코드 블록 (4바이트 × 400개)
VS08_CODE_UNIT  = 4              # 각 코드 길이 (예: "p500", "q000")
VS08_PAYLOAD_LEN = (VS08_BODY_LEN + VS08_COMMIT_LEN + VS08_OPT_LEN
                    + VS08_ICOLOR_LEN + VS08_ECOLOR_LEN
                    + VS08_PCODE_LEN + VS08_QCODE_LEN)   # 5839


@dataclass
class Header:
    length:    int
    msg_id:    str              # "VS08" 등
    blk_size:  int
    blk_count: int
    spare:     bytes = field(default_factory=lambda: b"\x00" * 8)

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        length, id_b, blk_size, blk_count, spare = struct.unpack(
            HEADER_FMT, data[:HEADER_SIZE]
        )
        return cls(length=length,
                   msg_id=id_b.rstrip(b"\x00").decode("ascii", errors="replace"),
                   blk_size=blk_size,
                   blk_count=blk_count,
                   spare=spare)

    def pack(self) -> bytes:
        id_b = self.msg_id.encode("ascii").ljust(4, b"\x00")[:4]
        return struct.pack(HEADER_FMT,
                           self.length, id_b,
                           self.blk_size, self.blk_count,
                           self.spare)


@dataclass
class MesMessage:
    header:  Header
    payload: bytes
    extra:   dict[str, Any] = field(default_factory=dict)

    @property
    def msg_id(self) -> str:
        return self.header.msg_id


# ─────────────────────────────────────────────
# 메시지 ID 상수
# ─────────────────────────────────────────────
class MsgId:
    VS98 = "VS98"   # RX: KeepAlive 요청
    VS99 = "VS99"   # TX: KeepAlive 응답
    VS09 = "VS09"   # TX: 서열 요청
    VS08 = "VS08"   # RX: 서열정보
    VS17 = "VS17"   # RX: 이미지 전송 요청
    VS03 = "VS03"   # TX: 판단결과
    VS04 = "VS04"   # RX: 판단결과 응답
    VS06 = "VS06"   # RX: 이미지 응답
    VS15 = "VS15"   # TX: 판정 후 이미지 전송 (바디번호 포함)
    VS16 = "VS16"   # TX: 이미지 재전송


# ─────────────────────────────────────────────
# 파서
# ─────────────────────────────────────────────
def parse_header(data: bytes) -> Header | None:
    if len(data) < HEADER_SIZE:
        return None
    return Header.unpack(data)


def _split_codes(block: bytes, unit: int) -> list[str]:
    out: list[str] = []
    for i in range(0, len(block), unit):
        c = block[i:i+unit].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
        if c:
            out.append(c)
    return out


def parse_vs08(payload: bytes) -> dict:
    """VS08 서열정보 파싱 (고정 레이아웃 5839바이트)."""
    if len(payload) < VS08_PAYLOAD_LEN:
        return {"raw": payload, "error": f"payload {len(payload)} < {VS08_PAYLOAD_LEN}"}

    p = 0
    body_number = payload[p:p+VS08_BODY_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    p += VS08_BODY_LEN
    commit      = payload[p:p+VS08_COMMIT_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    p += VS08_COMMIT_LEN
    options_219 = payload[p:p+VS08_OPT_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    p += VS08_OPT_LEN
    int_color   = payload[p:p+VS08_ICOLOR_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    p += VS08_ICOLOR_LEN
    ext_color   = payload[p:p+VS08_ECOLOR_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    p += VS08_ECOLOR_LEN
    p_block     = payload[p:p+VS08_PCODE_LEN]
    p += VS08_PCODE_LEN
    q_block     = payload[p:p+VS08_QCODE_LEN]

    return {
        "body_number": body_number,
        "commit":      commit,
        "options":     options_219,
        "int_color":   int_color,
        "ext_color":   ext_color,
        "p_codes":     _split_codes(p_block, VS08_CODE_UNIT),
        "q_codes":     _split_codes(q_block, VS08_CODE_UNIT),
    }


def parse_vs06(payload: bytes) -> dict:
    """VS06 이미지 응답 파싱 — 전문 = 파일명 + b"\\x00" + 패킷크기(uint32 LE).

    주의: 크기 필드는 널바이트를 포함할 수 있으므로(예: 1000 → e8 03 00 00)
    payload 를 널로 split 하면 안 된다. 첫 널까지만 파일명으로 보고,
    그 다음 4바이트를 고정 오프셋으로 읽는다.
    """
    sep = payload.find(b"\x00")
    if sep < 0:   # 구분자가 없으면 전체를 파일명으로 간주
        return {"filename": payload.decode("ascii", errors="replace"),
                "packet_size": 0}

    filename   = payload[:sep].decode("ascii", errors="replace")
    size_bytes = payload[sep + 1:sep + 1 + 4]
    packet_size = (int.from_bytes(size_bytes, "little")
                   if len(size_bytes) == 4 else 0)
    return {"filename": filename, "packet_size": packet_size}


# ─────────────────────────────────────────────
# 빌더 — 송신 전문 생성
# ─────────────────────────────────────────────
def _build(msg_id: str, payload: bytes = b"") -> bytes:
    blk_size  = len(payload)
    total_len = HEADER_SIZE + blk_size
    hdr = Header(length=total_len, msg_id=msg_id,
                 blk_size=blk_size, blk_count=1 if payload else 0)
    return hdr.pack() + payload


def build_vs99() -> bytes:
    """VS99 — KeepAlive 응답."""
    return _build(MsgId.VS99)


def build_vs09(commit: str, suffix: str = "0") -> bytes:
    """
    VS09 — 서열전송 요청.
      payload = commit(4) + suffix(1)
        suffix '0': 해당 커밋 차량 정보 요청
        suffix '1': 해당 커밋의 다음 차 정보 요청
    """
    cm  = commit.encode("ascii").ljust(4, b" ")[:4]
    sfx = suffix.encode("ascii").ljust(1, b" ")[:1]
    return _build(MsgId.VS09, cm + sfx)


def parse_vs09(payload: bytes) -> dict:
    """VS09 요청 파싱 (시뮬레이터/디버그용)."""
    commit = payload[:4].rstrip(b"\x00 ").decode("ascii", errors="replace").strip()
    suffix = payload[4:5].decode("ascii", errors="replace") if len(payload) >= 5 else ""
    return {"commit": commit, "suffix": suffix}


def _pack_codes(codes: list[str], block_len: int, unit: int) -> bytes:
    buf = bytearray(b" " * block_len)
    slots = block_len // unit
    for i, code in enumerate(codes[:slots]):
        off = i * unit
        buf[off:off+unit] = code.encode("ascii").ljust(unit, b" ")[:unit]
    return bytes(buf)


def build_vs08_payload(body_number: str, commit: str, options: str,
                       int_color: str, ext_color: str,
                       p_codes: list[str], q_codes: list[str]) -> bytes:
    """VS08 서열정보 payload (5839바이트 고정)."""
    body = body_number.encode("ascii").ljust(VS08_BODY_LEN, b" ")[:VS08_BODY_LEN]
    cm   = commit.encode("ascii").ljust(VS08_COMMIT_LEN, b" ")[:VS08_COMMIT_LEN]
    opts = options.encode("ascii").ljust(VS08_OPT_LEN, b" ")[:VS08_OPT_LEN]
    ic   = int_color.encode("ascii").ljust(VS08_ICOLOR_LEN, b" ")[:VS08_ICOLOR_LEN]
    ec   = ext_color.encode("ascii").ljust(VS08_ECOLOR_LEN, b" ")[:VS08_ECOLOR_LEN]
    pb   = _pack_codes(p_codes, VS08_PCODE_LEN, VS08_CODE_UNIT)
    qb   = _pack_codes(q_codes, VS08_QCODE_LEN, VS08_CODE_UNIT)
    return body + cm + opts + ic + ec + pb + qb


# ─────────────────────────────────────────────
# VS03 — 판단결과 전송 (총 32바이트 payload)
#   Char[10] body_number
#   Char[5]  judgement   ("OK" / "NG" — 좌측정렬 공백 패딩)
#   Char[3]  vision_code (비전구분코드, 예 "001")
#   Char[14] timestamp   (YYYYMMDDhhmmss)
# ─────────────────────────────────────────────
VS03_PAYLOAD_LEN = 32


def build_vs03(body_number: str, judgement: str,
               vision_code: str, timestamp: str = "") -> bytes:
    """VS03 판단결과 전송. timestamp 미지정 시 현재 시각으로 채움."""
    if not timestamp:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    bd = body_number.encode("ascii").ljust(10, b" ")[:10]
    jg = judgement.encode("ascii").ljust(5, b" ")[:5]
    vc = vision_code.encode("ascii").ljust(3, b" ")[:3]
    ts = timestamp.encode("ascii").ljust(14, b" ")[:14]
    return _build(MsgId.VS03, bd + jg + vc + ts)


def build_vs04(body_number: str, vision_code: str, timestamp: str = "") -> bytes:
    """VS04 — 판단결과 응답 (SDOP→VISION). body10+vcode3+ts14 = 27B."""
    if not timestamp:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    bd = body_number.encode("ascii").ljust(10, b" ")[:10]
    vc = vision_code.encode("ascii").ljust(3, b" ")[:3]
    ts = timestamp.encode("ascii").ljust(14, b" ")[:14]
    return _build(MsgId.VS04, bd + vc + ts)


def parse_vs04(payload: bytes) -> dict:
    if len(payload) < 27:
        return {"raw": payload, "error": f"payload {len(payload)} < 27"}
    return {
        "body_number": payload[0:10].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
        "vision_code": payload[10:13].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
        "timestamp":   payload[13:27].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
    }


def parse_vs03(payload: bytes) -> dict:
    if len(payload) < VS03_PAYLOAD_LEN:
        return {"raw": payload, "error": f"payload {len(payload)} < {VS03_PAYLOAD_LEN}"}
    return {
        "body_number": payload[0:10].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
        "judgement":   payload[10:15].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
        "vision_code": payload[15:18].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
        "timestamp":   payload[18:32].rstrip(b"\x00 ").decode("ascii", errors="replace").strip(),
    }


# ─────────────────────────────────────────────
# VS15 / VS16 — 판정 후 이미지 전송
#   Char[100] filename
#   Char[3]   vision_code  (예: "A03")
#   Char[2]   item_code    (예: "01")
#   Char[2]   ok_ng        ("OK"/"NG")
#   Char[5]   spare
#   Char[10]  body_number  (신규 추가)
#   byte[n]   image_data
# ─────────────────────────────────────────────
VS15_FNAME_LEN  = 100
VS15_VCODE_LEN  = 3
VS15_ICODE_LEN  = 2
VS15_OKNG_LEN   = 2
VS15_SPARE_LEN  = 5
VS15_BODY_LEN   = 10
VS15_HEAD_LEN   = (VS15_FNAME_LEN + VS15_VCODE_LEN + VS15_ICODE_LEN
                   + VS15_OKNG_LEN + VS15_SPARE_LEN + VS15_BODY_LEN)  # 122


def _build_vs15_payload(filename: str, vision_code: str, item_code: str,
                        ok_ng: str, body_number: str,
                        image_data: bytes, spare: str = "") -> bytes:
    fn = filename.encode("ascii").ljust(VS15_FNAME_LEN, b" ")[:VS15_FNAME_LEN]
    vc = vision_code.encode("ascii").ljust(VS15_VCODE_LEN, b" ")[:VS15_VCODE_LEN]
    ic = item_code.encode("ascii").ljust(VS15_ICODE_LEN, b" ")[:VS15_ICODE_LEN]
    ok = ok_ng.encode("ascii").ljust(VS15_OKNG_LEN, b" ")[:VS15_OKNG_LEN]
    sp = spare.encode("ascii").ljust(VS15_SPARE_LEN, b" ")[:VS15_SPARE_LEN]
    bd = body_number.encode("ascii").ljust(VS15_BODY_LEN, b" ")[:VS15_BODY_LEN]
    return fn + vc + ic + ok + sp + bd + image_data


def build_vs15(filename: str, vision_code: str, item_code: str,
               ok_ng: str, body_number: str,
               image_data: bytes, spare: str = "") -> bytes:
    return _build(MsgId.VS15, _build_vs15_payload(
        filename, vision_code, item_code, ok_ng, body_number, image_data, spare))


def build_vs16(filename: str, vision_code: str, item_code: str,
               ok_ng: str, body_number: str,
               image_data: bytes, spare: str = "") -> bytes:
    return _build(MsgId.VS16, _build_vs15_payload(
        filename, vision_code, item_code, ok_ng, body_number, image_data, spare))


def parse_vs15(payload: bytes) -> dict:
    if len(payload) < VS15_HEAD_LEN:
        return {"raw": payload, "error": f"payload {len(payload)} < {VS15_HEAD_LEN}"}
    p = 0
    fn = payload[p:p+VS15_FNAME_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();  p += VS15_FNAME_LEN
    vc = payload[p:p+VS15_VCODE_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();  p += VS15_VCODE_LEN
    ic = payload[p:p+VS15_ICODE_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();  p += VS15_ICODE_LEN
    ok = payload[p:p+VS15_OKNG_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();   p += VS15_OKNG_LEN
    sp = payload[p:p+VS15_SPARE_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();  p += VS15_SPARE_LEN
    bd = payload[p:p+VS15_BODY_LEN].rstrip(b"\x00 ").decode("ascii", errors="replace").strip();   p += VS15_BODY_LEN
    img = payload[p:]
    return {
        "filename":     fn,
        "vision_code":  vc,
        "item_code":    ic,
        "ok_ng":        ok,
        "spare":        sp,
        "body_number":  bd,
        "image_size":   len(img),
        "image_data":   img,
    }
