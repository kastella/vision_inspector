"""
scripts/generate_dummy_csv.py
더미 서열 CSV 생성 스크립트

사용법:
    python scripts/generate_dummy_csv.py [--count 1000] [--out data/dummy_sequence.csv]

규칙:
  - 차대번호(body_number): TH00000001 ~ TH00001000  (1씩 증가)
  - 커밋번호(commit):       0001 ~ 1000              (1씩 증가)
  - 사양값(options, int_color, ext_color, p_codes, q_codes): 고정
"""
from __future__ import annotations
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

# 스크립트를 어디서 실행해도 프로젝트 루트를 path에 추가
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from app.mes.sequence_manager import CSV_COLUMNS, CODE_SEP

# ──────────────────────────────────────────────
# 사양 세트 A (홀수 커밋: 0001, 0003, 0005 …)  ← 실제 VS08 패킷에서 추출
# ──────────────────────────────────────────────
OPTIONS_A   = "THLWD QUG L A3 2  EDS4C7 L MRRD31T2B 6SS1TPPP  BE1BB DM  FOC  AC12 KB 1CUOFBOEU  1F   P   HS7C G  2HBAA  U  D ACB  A      LT  S  B HM    2P    C M D2 PO    ED SPL O B MH  A   UVBSA A RCE  A    H    NTU 1 TUFU H PU N 3  "
INT_COLOR_A = "WK"
EXT_COLOR_A = "SWP"
P_CODES_A   = [
    "V94J", "2JH7", "0050", "B30",  "B30",  "400",  "Q30",  "Q51",  "Q90",  "X",
    "X",    "Q40",  "L10",  "Q00",  "X",    "Q40",  "M04",  "J95",  "T00",  "Q00",
    "QF70", "E31",  "Q72",  "QU20", "QL70", "QC50", "F00",  "QW70", "Q60L", "Q60R",
    "QG60", "QL30", "Q00L", "Q00R", "X",    "X",    "Q27",  "Q10",  "X",    "Q25",
    "Q81",  "Q75",  "Q00",  "Q50",  "Q25",  "F60",  "X",    "Q50",  "L60",  "X",
    "Q67",  "Q50",  "Q60",  "X",    "X",    "5-G",  "F10",  "Q20",  "X",    "X",
    "J30",  "X",    "X",    "R70",  "Q00",  "F70",  "M",    "X",    "X",    "SAN6",
    "X",    "X",    "H10",  "X",    "X",    "X",    "H76",  "X",    "U11",  "Q30",
    "X",    "X",    "T7",   "X",    "Q41",  "Q30",  "Q46",  "Q46",  "Q05",  "Q05",
    "X",    "Q10",  "Q10",  "QL60", "QR60", "X",    "P90",  "QBA",  "X",    "PUD0",
    "PUD0", "Q70",  "4R50", "QUD",  "QUD",  "Q51",  "Q64",  "B00",  "Q60",  "QA60",
    "Q00",  "Q00",  "Q00",  "Q00",  "Q00",  "N56",  "N56",  "PL20", "PR20", "Q57",
    "Q20",  "Q50",  "2000", "Q51",  "QL20", "QR20", "Q00",  "Q00",  "Q00",  "Q20",
    "Q20",  "Q55",  "Q05",  "L20",  "X",    "X",    "X",    "QAA",  "QAB",  "ANTI",
    "X",    "QL50", "QR50", "Q00",  "Q10",  "Q00",  "Q00",  "M16",  "QAT",  "LQ11",
    "RQ11", "LQ56", "RQ62", "Q00L", "Q00R", "P00L", "P00R", "LP12", "RP12", "LP00",
    "RP00", "Q00",  "QCAB", "X",    "Q10B", "D00",  "Q00",  "Q50",  "X",    "X",
    "X",    "X",    "Q00",  "QAF",  "Q10",  "Q50",  "Q60",  "SPP",  "X",    "X",
    "X",    "Q53",  "Q56",  "200",  "Q22",  "Q22",  "T00",  "X",    "QF50", "QR50",
    "4X",   "X",    "X",    "X",    "X",    "T00",  "QR00", "Q20",  "P20",  "LHZN",
    "LBWD", "LAJJ", "LCJA", "JP29", "KJ49", "LA15", "MA15", "LAAW", "LCXG", "E80",
    "LAAH", "LAAF", "X",    "E01",  "QM12", "T43",  "B74",  "X",    "Q50",  "Q51",
    "Q51",  "LAAT", "X",    "X",    "X",    "QL52", "QR52", "PG55", "Q22",  "X",
    "X",    "Q500", "BC50", "X",    "X",    "X",    "QJ60", "X",    "Q60",  "X",
    "X",    "S01",  "X",    "X",    "X",    "X",    "Q15",  "X",    "X",    "X",
    "X",    "X",    "Q35",  "QF10", "QAA",  "X",    "QAB",  "Q40",  "Q40",  "X",
    "QAA",  "X",    "F450", "8100", "X",    "X",    "Q02",  "Q02",  "X",    "X",
    "X",    "Q10",  "T20",  "Q21",  "Q21",  "X",    "Q00",  "QC70", "X",    "Q01L",
    "Q01R", "X",
]
Q_CODES_A   = [
    "ASQA", "Q03A", "P03A", "X",    "QAIF", "CY4P", "QAAP", "QAAP",
    "Q00B", "Q00B", "QAKB", "Q00B", "Q10A", "Q10A", "Q00A", "Q00A",
    "Q10B", "Q10B", "Q50A", "Q50A", "Q00B", "Q00B", "Q50B", "QAA2",
    "QAE2", "QAAB", "QAA",  "Q06D", "Q50B", "QB10", "QABB", "X",
    "Q50P", "QMAP", "QAEP", "J82P", "K82P", "QAAB", "QBJB", "Q00B",
    "Q00B", "PEAF", "Q56P", "GRT2", "FVA2", "HHA2", "X",    "X",
    "J50B", "K50B", "L50B", "M50B", "QAAB", "Q00P", "875B", "QAA",
    "JABB", "KAKB", "L20B", "M20B", "X",    "X",    "Q00A", "Q00A",
    "Q00P", "J10P", "K20P", "J20P", "K20P", "Q10B", "Q00B", "Q00B",
    "J00A", "K00A", "X",    "X",    "X",    "X",    "X",    "J00A",
    "K00A", "L00A", "M00A",
]

# ──────────────────────────────────────────────
# 사양 세트 B (짝수 커밋: 0002, 0004, 0006 …)  ← X9W 0108749788 패킷
# ──────────────────────────────────────────────
OPTIONS_B   = "T9RWH Z7H   A7 8M1E S  6 EW LDS32A2WFZL 2S PPBM R3WLADD   WH  DC41 BMOA2AS 7 4C 2GGBEA3H1O  9PNPGC        RAAPA2CCAD N LABB     B  E2 CPR B E3 T   HE  C  HA   M  COT A  SA WEE S  ACWOA    L  E     2SX  1  E E  H   E 3  "
INT_COLOR_B = "OVS"
EXT_COLOR_B = "SWP"
P_CODES_B   = [
    "8VK2", "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "E2",   "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "V90",  "X",    "X",    "X",    "X",
    "X",    "X",    "V10",  "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V10",  "V10",  "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "VH51", "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "V00",  "V00",  "V00",  "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "V00",
    "V10L", "V10R", "V10L", "V10R", "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V00",  "V00",  "V00",  "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "V00",  "V00",  "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V90",  "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "V50",  "V50",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "V00",
    "X",    "X",    "X",    "X",    "X",    "V11",  "V91",  "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "E60",  "V00",  "X",    "X",    "V",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "VC50", "VEA",  "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "V00",  "V00",  "V00",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "V00",  "V00",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V10L", "V10R", "VL11", "VR11",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "V35",  "X",    "X",    "V33",  "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "V150", "V150", "N70",  "X",    "X",    "V00",  "V15",
    "V30",  "V00",  "V00",  "X",    "UWF",  "X",    "UWH",  "UWS",
    "X",    "X",    "V09",  "P59",  "X",    "X",    "X",    "X",
    "Y",    "VD00", "V05",  "V05",  "V00",  "V00",  "X",    "X",
    "V09",  "X",    "X",    "V10L", "V10R", "VL10", "VR10", "X",
    "X",    "V60",  "V90",  "X",    "V90",  "V11",  "X",    "V01",
    "X",    "V00L", "V00R", "V90",  "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "VN10",
    "V90",  "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V50",  "X50",  "V10",  "X",
    "V00",  "X",    "V90",  "X",    "X",    "X",    "X",    "X",
    "V00",  "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V00",  "V00",  "V10",  "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "V00",  "VC00",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V01L", "V01R", "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "V00",  "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "V10",
    "V32",  "T60",  "V00",  "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "V07",  "X",    "X",    "V90",
    "X",    "V02",  "V02",  "X",    "X",    "X",    "LV01", "RV01",
    "LV01", "RV01", "X",    "X",    "X",    "X",    "X",    "X",
    "VL01", "VR01", "CV01", "DV01", "X",    "X",    "X",    "X",
    "V90",  "X",    "X",    "VT90", "X",    "V90",  "X",    "X",
    "X",    "X",    "B01",  "X",    "X",    "X",    "V00",  "V10",
    "X",    "X",    "X",    "X",    "V14",  "V00",  "V01",  "X",
    "V10",  "V",    "GTL",  "X",    "X",    "X",    "V10",  "X",
    "X",    "X",    "X",    "V10",  "V10",  "V05",  "V05",  "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "V90",  "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "HBAS", "HAWQ", "X",    "HAWH", "VA37",
    "QB02", "WA23", "RA23", "HASM", "HAXN", "X",    "X",    "X",
    "X",    "X",    "HATJ", "KAST", "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "V01",  "V01",  "HASL", "X",    "X",
    "X",    "X",    "VL16", "VR16", "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "VL12", "VM11", "X",    "VH01", "X",
    "V00",  "X",    "X",    "V10",  "R00",  "X",    "V00",  "X",
    "V02",  "VB11", "UA0",  "V07",  "X",    "X",    "V15",  "9V01",
    "X",    "V03",  "C05",  "X",    "V10",  "V42",  "VF14", "X",
    "V7",   "V10",  "VH91", "V90",  "V90",  "SF10", "VD90", "X",
    "A851", "8200", "X",    "VD11", "V80D", "V80P", "H02",  "V00",
    "X",    "V10",  "X",    "X",    "V10",  "VA10", "V00",  "V00",
    "X",    "X",    "X",    "X",    "VE00",
]
Q_CODES_B   = [
    "TAWS", "X",    "X",    "X",    "X",    "V30S", "Q30S", "V00S",
    "X",    "V93S", "V50S", "R50S", "V50S", "R50S", "X",    "X",
    "X",    "X",    "X",    "X",    "V00S", "T00S", "V00S", "T00S",
    "V00S", "T00S", "V00S", "T00S", "X",    "V90S", "T90S", "X",
    "X",    "X",    "X",    "X",    "VC90", "V80W", "X",    "V90S",
    "T90S", "V95S", "X",    "VC90", "V90S", "VH90", "VG90", "V90S",
    "V90S", "V90S", "V57P", "V65P", "V51D", "Q51D", "V90S", "V01W",
    "X",    "V00S", "V11S", "V10W", "X",    "X",    "V00D", "X",
    "V00P", "X",    "VC0P", "X",    "V10P", "V01P", "6122", "5102",
    "V362", "Q362", "X",    "X",    "X",    "V90W", "V90W", "X",
    "V23J", "T23J", "U20S", "W20S", "X",    "X",    "X",    "X",
    "X",    "X",    "V00S", "X",    "V64S", "X",    "V10S", "V04P",
    "X",    "V90P", "X",    "X",    "VABF", "VBRF", "V75F", "V75F",
    "X",    "X",    "X",    "X",    "X",    "X",    "L01D", "R01D",
    "X",    "X",    "V01P", "X",    "X",    "X",    "X",    "X",
    "V05P", "X",    "T05P", "X",    "S03P", "X",    "R03P", "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "VJ91", "X",    "X",    "V00L", "T00L", "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "X",    "X",    "X",    "X",    "X",    "X",    "X",    "X",
    "V10S", "V10S", "X",    "X",    "X",    "X",    "V50P", "T50P",
    "V50P", "T50P", "V50D", "T50D", "V50D", "T50D",
]


def _pad_options(opts: str) -> str:
    return opts[:219].ljust(219)


def generate(count: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 세트 A (홀수), 세트 B (짝수) 사전 계산
    opts_a = _pad_options(OPTIONS_A);  opts_b = _pad_options(OPTIONS_B)
    pc_a   = CODE_SEP.join(P_CODES_A); pc_b   = CODE_SEP.join(P_CODES_B)
    qc_a   = CODE_SEP.join(Q_CODES_A); qc_b   = CODE_SEP.join(Q_CODES_B)
    now_str = datetime.now().isoformat(timespec="seconds")

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wr.writeheader()
        for i in range(1, count + 1):
            body_number = f"TH{i:08d}"
            commit      = f"{i:04d}"
            if i % 2 == 1:   # 홀수 → 세트 A
                opts, ic, ec, pc, qc = opts_a, INT_COLOR_A, EXT_COLOR_A, pc_a, qc_a
            else:             # 짝수 → 세트 B
                opts, ic, ec, pc, qc = opts_b, INT_COLOR_B, EXT_COLOR_B, pc_b, qc_b
            wr.writerow({
                "body_number":  body_number,
                "commit":       commit,
                "options":      opts,
                "int_color":    ic,
                "ext_color":    ec,
                "p_codes":      pc,
                "q_codes":      qc,
                "received_at":  now_str,
                "inspected_at": "",
                "status":       "",
            })

    print(f"생성 완료: {out_path}  ({count}건)")


def main() -> None:
    ap = argparse.ArgumentParser(description="더미 서열 CSV 생성")
    ap.add_argument("--count", type=int, default=9999, help="생성할 행 수 (기본 9999)")
    ap.add_argument("--out", default="data/dummy_sequence.csv",
                    help="출력 경로 (기본 data/dummy_sequence.csv)")
    args = ap.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _root / out_path

    generate(args.count, out_path)


if __name__ == "__main__":
    main()
