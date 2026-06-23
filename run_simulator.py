"""
run_simulator.py — SDOP 서버 시뮬레이터 진입점

실제 구현은 app/mes/simulator.py 에 일원화되어 있다.
이 파일은 저장소 루트에서 바로 실행하기 위한 얇은 래퍼다.

실행:
    python run_simulator.py

동등한 실행:
    python -m app.mes.simulator
"""
from __future__ import annotations
import sys
from pathlib import Path

# 저장소 루트를 import 경로에 추가 (어디서 실행하든 app 패키지 인식)
_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from app.mes.simulator import main

if __name__ == "__main__":
    main()
