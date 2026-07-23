"""
app/core/filename_template.py

검사 결과 파일명 템플릿 — 렌더링 + 역파싱.

템플릿 토큰:
  {vehicle_id}  차대번호 (frame.vehicle_data.id / .vin / OCR 텍스트)
  {ts}          YYYYMMDD_HHMMSS
  {date}        YYYYMMDD
  {time}        HHMMSS
  {yyyy} {mm} {dd} {HH} {MM} {SS}   개별 날짜/시간 성분
  {result}      OK | NG
  {recipe}      레시피/차종 이름
  {seq}         시퀀스 번호
  {options}     JudgementConfig.option_keys 의 사양 값을 콤마로 연결
                (예: "alc_code,219" → "KA01B,Y")

사용 예:
  pattern = "{vehicle_id}_{ts}_{options}_{result}"
  → "A1B2C3D4_20260411_093125_KA01B,Y_OK.jpg"
"""
from __future__ import annotations
import re
from datetime import datetime
from pathlib import Path
from typing import Any


# ── 토큰별 역파싱용 정규식 ─────────────────────────
_TOKEN_REGEX: dict[str, str] = {
    "vehicle_id": r"[^_/\\]+",
    "ts":         r"\d{8}_\d{6}",
    "date":       r"\d{8}",
    "time":       r"\d{6}",
    "yyyy":       r"\d{4}",
    "mm":         r"\d{2}",
    "dd":         r"\d{2}",
    "HH":         r"\d{2}",
    "MM":         r"\d{2}",
    "SS":         r"\d{2}",
    "result":     r"OK|NG|WARN",
    "recipe":     r"[^_/\\]+",
    "seq":        r"\d+",
    "options":    r"[^/\\]*?",
}

# 빈 문자열로 렌더될 수 있는 토큰.
# sanitize() 가 연속 언더바를 하나로 합치므로 "A_{options}_OK" 에서 options 가
# 비면 "A_OK" 가 된다. 역파싱하려면 '토큰 + 뒤 구분자'를 통째로 선택적으로
# 취급해야 한다. (아래 pattern_to_regex 참조)
_EMPTYABLE_TOKENS = {"options"}
# 위 처리에서 쓰는 '비어있지 않은' 형태 (lazy — 뒤 구분자를 만나면 멈춘다)
_TOKEN_REGEX_NONEMPTY: dict[str, str] = {"options": r"[^/\\]+?"}
# 토큰 앞뒤에서 구분자로 인정하는 문자
_SEPARATORS = ("_", "-")

_TOKEN_RE = re.compile(r"\{([a-zA-Z_]+)\}")
# Windows + POSIX 모두에서 금지되는 문자
_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# ─────────────────────────────────────────────
# 렌더링
# ─────────────────────────────────────────────
def _extract_vehicle_id(frame: Any) -> str:
    vdata = getattr(frame, "vehicle_data", None) or {}
    for key in ("id", "vin", "vehicle_id"):
        v = vdata.get(key)
        if v:
            return str(v)
    ocr_items = getattr(frame, "all_ocr_items", None) or []
    if ocr_items and getattr(ocr_items[0], "text", ""):
        return str(ocr_items[0].text)
    return "unknown"


def _extract_options(frame: Any, option_keys: list[str]) -> str:
    if not option_keys:
        return ""
    vdata = getattr(frame, "vehicle_data", None) or {}
    specs = vdata.get("specs") or {}
    parts: list[str] = []
    for k in option_keys:
        k = (k or "").strip()
        if not k:
            continue
        if k in vdata:
            v = vdata.get(k)
        else:
            v = specs.get(k, "")
        parts.append("" if v is None else str(v))
    return ",".join(parts)


def build_token_dict(
    frame: Any,
    option_keys: list[str] | None = None,
    ts: datetime | None = None,
) -> dict[str, str]:
    ts = ts or getattr(frame, "timestamp", None) or datetime.now()
    result = getattr(frame, "final_result", "")
    result_str = result.value if hasattr(result, "value") else str(result)
    return {
        "vehicle_id": _extract_vehicle_id(frame),
        "ts":   ts.strftime("%Y%m%d_%H%M%S"),
        "date": ts.strftime("%Y%m%d"),
        "time": ts.strftime("%H%M%S"),
        "yyyy": ts.strftime("%Y"),
        "mm":   ts.strftime("%m"),
        "dd":   ts.strftime("%d"),
        "HH":   ts.strftime("%H"),
        "MM":   ts.strftime("%M"),
        "SS":   ts.strftime("%S"),
        "result":  result_str,
        "recipe":  getattr(frame, "recipe_name", "") or "",
        "seq":     str(getattr(frame, "sequence_no", 0) or 0),
        "options": _extract_options(frame, option_keys or []),
    }


def sanitize(name: str) -> str:
    """파일시스템 금지 문자 제거 + 공백/연속 언더바 정리"""
    name = _INVALID_CHARS_RE.sub("_", name)
    name = re.sub(r"_+", "_", name).strip("_ .")
    return name or "file"


def render_filename(
    pattern: str,
    frame: Any,
    option_keys: list[str] | None = None,
    ext: str = "jpg",
) -> str:
    """
    템플릿과 프레임으로 파일명 생성. 확장자는 별도 인자.
    미지 토큰은 빈 문자열로 치환한다.
    """
    tokens = build_token_dict(frame, option_keys)

    def _sub(m: re.Match) -> str:
        key = m.group(1)
        return tokens.get(key, "")

    rendered = _TOKEN_RE.sub(_sub, pattern or "{ts}_{result}")
    base = sanitize(rendered)
    return f"{base}.{ext.lstrip('.')}"


# ─────────────────────────────────────────────
# 역파싱 (파일명 → 토큰 dict)
# ─────────────────────────────────────────────
def pattern_to_regex(pattern: str, exts: tuple[str, ...] = ("jpg", "jpeg", "png", "bmp")) -> re.Pattern:
    """
    템플릿을 역파싱용 정규식으로 변환.
    중복 토큰은 두 번째부터 비캡처 그룹으로 처리한다.
    """
    parts = re.split(r"(\{[a-zA-Z_]+\})", pattern or "")
    out: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(parts):
        p = parts[i]
        if not (p.startswith("{") and p.endswith("}")):
            out.append(re.escape(p))
            i += 1
            continue

        tok = p[1:-1]
        tok_re = _TOKEN_REGEX.get(tok)
        if tok_re is None:
            out.append(re.escape(p))
            i += 1
            continue

        # 빈 값이 될 수 있는 토큰이고 바로 뒤에 구분자가 오면
        # '토큰+구분자'를 하나의 선택적 그룹으로 만든다.
        # (렌더 시 값이 비면 구분자까지 사라지기 때문)
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        if (tok in _EMPTYABLE_TOKENS and tok not in seen
                and nxt[:1] in _SEPARATORS):
            body = _TOKEN_REGEX_NONEMPTY.get(tok, tok_re)
            out.append(f"(?:(?P<{tok}>{body}){re.escape(nxt[0])})?")
            seen.add(tok)
            parts[i + 1] = nxt[1:]      # 그룹이 소비한 구분자는 제거
            i += 1
            continue

        if tok in seen:
            out.append(f"(?:{tok_re})")
        else:
            out.append(f"(?P<{tok}>{tok_re})")
            seen.add(tok)
        i += 1

    ext_group = "|".join(re.escape(e) for e in exts)
    return re.compile("^" + "".join(out) + rf"\.(?:{ext_group})$", re.IGNORECASE)


def parse_filename(pattern: str, filename: str) -> dict[str, str] | None:
    """파일명을 템플릿으로 파싱. 실패 시 None."""
    name = Path(filename).name
    rx = pattern_to_regex(pattern)
    m = rx.match(name)
    if not m:
        return None
    return m.groupdict()


def humanize_ts(token: str) -> str:
    """'20260411_093125' → '2026-04-11 09:31:25'"""
    if not token:
        return ""
    try:
        if "_" in token and len(token) == 15:
            return f"{token[:4]}-{token[4:6]}-{token[6:8]} {token[9:11]}:{token[11:13]}:{token[13:15]}"
        if len(token) == 8:
            return f"{token[:4]}-{token[4:6]}-{token[6:8]}"
        if len(token) == 6:
            return f"{token[:2]}:{token[2:4]}:{token[4:6]}"
    except Exception:
        pass
    return token
