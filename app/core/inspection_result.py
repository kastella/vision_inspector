"""
app/core/inspection_result.py

★ 핵심 공통 인터페이스 ★
Cognex 툴이든 OpenCV/YOLO든 판정 엔진에 전달하기 전에
반드시 이 형식으로 변환한다.

흐름:
  [Cognex 결과]  ──→  CognexAdapter.to_inspection_frame()  ──┐
  [ONNX 결과]    ──→  OnnxAdapter.infer()                  ──┼──→ InspectionFrame ──→ JudgementEngine
  [OpenCV 측정]  ──→  MeasurementAdapter.to_spc_variables() ─┘
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional
import numpy as np


class JudgeResult(str, Enum):
    OK = "OK"
    NG = "NG"
    SKIP = "SKIP"
    ERROR = "ERROR"


# ─────────────────────────────────────────────
# SPC 측정 변수 — 공통 단위 (mm)
# Cognex Caliper 결과도, OpenCV 측정 결과도
# 모두 이 형식으로 변환 후 판정 엔진에 전달
# ─────────────────────────────────────────────
@dataclass
class SpcVariable:
    id: str                         # "M1", "M2" ...
    name: str                       # "가로 폭"
    value_mm: float                 # 측정값 (mm)
    nominal_mm: float               # 기준값 (mm)
    upper_tol: float                # 상한 공차
    lower_tol: float                # 하한 공차
    source: str = "opencv"          # "opencv" | "cognex"

    # 서브픽셀 에지 좌표 (선택, 디버깅용)
    edge_px: Optional[list] = None

    @property
    def upper_limit(self) -> float:
        return self.nominal_mm + self.upper_tol

    @property
    def lower_limit(self) -> float:
        return self.nominal_mm - self.lower_tol

    @property
    def deviation(self) -> float:
        return self.value_mm - self.nominal_mm

    @property
    def in_tolerance(self) -> bool:
        return self.lower_limit <= self.value_mm <= self.upper_limit

    @property
    def result(self) -> JudgeResult:
        return JudgeResult.OK if self.in_tolerance else JudgeResult.NG

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "value_mm": round(self.value_mm, 4),
            "nominal_mm": self.nominal_mm,
            "upper_tol": self.upper_tol,
            "lower_tol": self.lower_tol,
            "upper_limit": self.upper_limit,
            "lower_limit": self.lower_limit,
            "deviation": round(self.deviation, 4),
            "in_tolerance": self.in_tolerance,
            "result": self.result.value,
            "source": self.source,
        }


# ─────────────────────────────────────────────
# YOLO / Cognex 탐지 결과
# ─────────────────────────────────────────────
@dataclass
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    bbox_px: list                   # [x1, y1, x2, y2]
    source: str = "yolo"            # "yolo" | "cognex"
    tool_id: str = ""               # 어느 툴의 결과인지


# ─────────────────────────────────────────────
# OCR 결과
# ─────────────────────────────────────────────
@dataclass
class OcrItem:
    text: str
    confidence: float
    bbox_px: Optional[list] = None
    source: str = "paddleocr"       # "paddleocr" | "easyocr" | "cognex"
    vehicle_db_match: Optional[bool] = None  # 차량 DB 일치 여부
    vehicle_data: Optional[dict] = None      # 매칭된 차량 데이터


# ─────────────────────────────────────────────
# 카메라 1장 검사 결과
# ─────────────────────────────────────────────
@dataclass
class CameraFrame:
    camera_index: int
    camera_label: str
    image: Optional[np.ndarray] = None       # 원본 이미지
    result_image: Optional[np.ndarray] = None  # 결과 오버레이 이미지

    detections: list[DetectionItem] = field(default_factory=list)
    spc_variables: list[SpcVariable] = field(default_factory=list)
    ocr_items: list[OcrItem] = field(default_factory=list)

    frame_result: JudgeResult = JudgeResult.OK
    ng_reasons: list[str] = field(default_factory=list)

    inference_ms: float = 0.0
    measurement_ms: float = 0.0


# ─────────────────────────────────────────────
# 전체 검사 프레임 — 판정 엔진 입력
# (모든 카메라 결과 + 메타 정보 통합)
#
# ★ 이 객체가 Cognex/OpenCV 어떤 소스든
#   판정 엔진(JudgementEngine)에 전달되는
#   유일한 공통 인터페이스입니다.
# ─────────────────────────────────────────────
@dataclass
class InspectionFrame:
    recipe_name: str
    timestamp: datetime = field(default_factory=datetime.now)
    sequence_no: int = 0

    camera_frames: list[CameraFrame] = field(default_factory=list)

    # 판정 전 집계 (판정 엔진이 채움)
    all_spc_variables: list[SpcVariable] = field(default_factory=list)
    all_detections: list[DetectionItem] = field(default_factory=list)
    all_ocr_items: list[OcrItem] = field(default_factory=list)

    # 판정 결과 (JudgementEngine이 채움)
    final_result: JudgeResult = JudgeResult.OK
    ng_reasons: list[str] = field(default_factory=list)
    vehicle_data: Optional[dict] = None

    total_ms: float = 0.0
    meta: dict = field(default_factory=dict)   # 트리거 부가 정보 (거리값 등)

    def collect(self):
        """카메라 프레임들에서 전체 변수 집계 (판정 전 호출)"""
        self.all_spc_variables = []
        self.all_detections = []
        self.all_ocr_items = []
        for cf in self.camera_frames:
            self.all_spc_variables.extend(cf.spc_variables)
            self.all_detections.extend(cf.detections)
            self.all_ocr_items.extend(cf.ocr_items)

    def to_dict(self) -> dict:
        return {
            "recipe_name": self.recipe_name,
            "timestamp": self.timestamp.isoformat(),
            "sequence_no": self.sequence_no,
            "final_result": self.final_result.value,
            "ng_reasons": self.ng_reasons,
            "spc_variables": [v.to_dict() for v in self.all_spc_variables],
            "detections": [
                {"class_name": d.class_name, "confidence": d.confidence,
                 "source": d.source}
                for d in self.all_detections
            ],
            "ocr_items": [
                {"text": o.text, "confidence": o.confidence,
                 "vehicle_db_match": o.vehicle_db_match, "source": o.source}
                for o in self.all_ocr_items
            ],
            "vehicle_data": self.vehicle_data,
            "total_ms": round(self.total_ms, 1),
        }
