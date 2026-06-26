"""
tests/conftest.py
pytest 공통 설정 — 테스트 격리(isolation)를 보장하는 fixture 모음.

핵심 아이디어:
  판정 엔진은 두 개의 '전역 상태'에 의존한다.
    ① engine._vehicle_db_cache  — 차량 DB 파일 캐시 (모듈 전역 dict)
    ② VehicleContext._instance  — 차종 컨텍스트 싱글턴
  테스트끼리 이 전역 상태가 새면 한 테스트가 다른 테스트를 오염시킨다.
  그래서 매 테스트 전후로 둘 다 초기화한다(autouse → 모든 테스트에 자동 적용).
"""
from __future__ import annotations
import os

# Qt 위젯/QObject 가 디스플레이 없이도 동작하도록 헤드리스 플랫폼 강제.
# (Qt import 보다 먼저 설정해야 효과가 있으므로 파일 맨 위에서 처리)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from app.judgement import engine as engine_module
from app.core.vehicle_type import VehicleContext


@pytest.fixture(autouse=True)
def _isolate_global_state():
    # ── Arrange: 테스트 시작 전 전역 상태를 깨끗이 비운다 ──
    engine_module._vehicle_db_cache.clear()
    VehicleContext._instance = None

    yield  # 여기서 개별 테스트가 실행된다

    # ── Teardown: 테스트가 남긴 전역 상태를 다시 비운다 ──
    engine_module._vehicle_db_cache.clear()
    VehicleContext._instance = None
