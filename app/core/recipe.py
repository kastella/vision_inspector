"""
app/core/recipe.py
검사 설정 데이터클래스 모음.
파일 I/O 는 VehicleTypeRepository(vehicle_type.py) 가 담당한다.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


# ─────────────────────────────────────────────
# 카메라 설정
# ─────────────────────────────────────────────
@dataclass
class CameraConfig:
    serial: str = ""                # Basler 시리얼번호 (빈값이면 첫 번째 카메라)
    label: str = "CAM"
    exposure_us: float = 10000.0
    gain_db: float = 0.0
    width: int = 1920
    height: int = 1080
    offset_x: int = 0
    offset_y: int = 0
    trigger_mode: str = "software"  # software | hardware
    enabled: bool = True
    # 카메라별 검사 항목 선택
    use_inference:   bool = False   # AI 추론 (YOLO)
    use_measurement: bool = False   # OpenCV 측정/캘리퍼
    use_ocr:         bool = False   # OCR
    # 캘리브레이션 (렌즈 스펙 기반 자동 계산 또는 수동 설정)
    focal_length_mm:    float = 0.0   # 렌즈 초점거리 (mm)
    sensor_width_mm:    float = 0.0   # 센서 폭 (mm)  — 0이면 미설정
    working_distance_mm: float = 0.0  # 작업거리 (mm)
    px_per_mm:          float = 0.0   # px/mm (0이면 자동 계산 또는 미설정)


# ─────────────────────────────────────────────
# 추론 설정 (하위 호환용 — 신규는 InspectionTool 사용)
# ─────────────────────────────────────────────
@dataclass
class InferenceConfig:
    engine: str = "yolo"
    model_path: str = ""
    confidence_threshold: float = 0.6
    iou_threshold: float = 0.45
    device: str = "auto"
    roi: list = field(default_factory=list)
    ok_classes: list = field(default_factory=list)
    px_per_mm: float = 1.0   # 픽셀/mm — 캘리퍼 치수 변환용


# ─────────────────────────────────────────────
# 검사 툴 — 카메라 안에 여러 개 배치 가능
# ─────────────────────────────────────────────
@dataclass
class InspectionTool:
    id: str = ""                    # 고유 ID (예: "T1")
    name: str = ""                  # 표시명 (예: "ALC 코드 검사")
    camera_index: int = 0
    engine: str = "yolo"            # yolo | barcode | caliper | pattern | none
    model_path: str = ""            # 추론 모델 경로 (.onnx / .pt)
    ok_classes: list = field(default_factory=list)   # 항상 OK 클래스 목록
    spec_key: str = ""              # VehicleType.specs 연결 키
    confidence_threshold: float = 0.6
    iou_threshold: float = 0.45
    device: str = "auto"
    roi: list = field(default_factory=list)          # [x,y,w,h] 선택적


# ─────────────────────────────────────────────
# 측정 항목 — 캘리퍼/원/각도
# ─────────────────────────────────────────────
@dataclass
class MeasurementItem:
    id: str = ""                    # "M1", "M2" ...
    name: str = ""                  # 사용자 표시명
    type: str = "caliper"           # caliper | circle | angle | area
    camera_index: int = 0

    # 캘리퍼: 두 점 (픽셀 좌표)
    p1: list = field(default_factory=lambda: [0, 0])
    p2: list = field(default_factory=lambda: [0, 0])
    # 원: 중심 + 반경 (픽셀)
    center: list = field(default_factory=lambda: [0, 0])
    radius_px: float = 0.0
    # 각도: 세 점
    p_vertex: list = field(default_factory=lambda: [0, 0])
    p_arm1:   list = field(default_factory=lambda: [0, 0])
    p_arm2:   list = field(default_factory=lambda: [0, 0])

    # 공차 (mm)
    nominal_mm: float = 0.0
    upper_tol: float = 0.5
    lower_tol: float = 0.5

    # SPC 활성화
    spc_enabled: bool = True
    spc_subgroup: int = 5           # X̄-R 서브그룹 크기

    # 엣지 탐색 파라미터
    edge_threshold1: int = 50
    edge_threshold2: int = 150
    subpixel: bool = True


# ─────────────────────────────────────────────
# OCR 설정
# ─────────────────────────────────────────────
@dataclass
class OcrConfig:
    enabled: bool = True
    engine: str = "paddleocr"       # paddleocr | easyocr | qwen3vl
    camera_index: int = 0
    roi: list = field(default_factory=lambda: [0, 0, 0, 0])  # x,y,w,h
    lang: str = "korean"
    pattern: str = ""               # 정규식 패턴 필터 (비면 전체 허용)
    compare_vehicle_db: bool = True # 차량 DB 비교 여부
    # Qwen3-VL 전용
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"  # 4B / 7B / 30B-A3B
    quantize: bool = False          # CUDA 전용 8-bit 양자화 (VRAM 절약)


# ─────────────────────────────────────────────
# 트리거 항목
# ─────────────────────────────────────────────
@dataclass
class TriggerItem:
    id: str = ""
    name: str = ""
    enabled: bool = True
    type: str = "software"          # software | dio | distance

    # 카메라 할당: [] = 전체, [0, 2] = CAM0 + CAM2
    camera_indices: list = field(default_factory=list)

    # ── DIO 접점 ──────────────────────────────
    dio_port: str = ""              # 예: COM3, /dev/ttyUSB0, 192.168.1.10:502
    dio_protocol: str = "modbus_tcp"  # modbus_tcp | modbus_rtu | digital_in
    dio_edge: str = "rising"        # rising | falling
    dio_debounce_ms: int = 10
    # 사전조건 접점: 이 접점들이 모두 ON 상태여야 트리거 대기 (순서 무관)
    dio_prereq_channels: list = field(default_factory=list)   # [1, 3] 예: 1번·3번 접점 ON 필요
    # 트리거 접점: 사전조건 만족 상태에서 이 접점 중 하나에 엣지가 오면 트리거 실행
    dio_trigger_channels: list = field(default_factory=list)  # [2] 예: 2번 접점 엣지 → 트리거

    # ── 거리 센서 ─────────────────────────────
    dist_port: str = ""             # 시리얼 포트 또는 TCP 호스트:포트
    dist_protocol: str = "serial"   # serial | tcp
    dist_baudrate: int = 9600
    dist_threshold_mm: float = 0.0  # 트리거 거리 (mm)
    dist_window_mm: float = 5.0     # ±허용 범위 (mm)
    dist_direction: str = "any"     # rising | falling | any (값 진입 방향)


# ─────────────────────────────────────────────
# 판정 조건
# ─────────────────────────────────────────────
@dataclass
class JudgementConfig:
    # 필수 감지 클래스 (누락 검사)
    required_classes: list = field(default_factory=list)
    # 차량 DB 비교 필드
    vehicle_db_path: str = "vehicle_db/vehicles.json"
    vehicle_id_field: str = "ocr_result"     # 차량 DB 조회 키
    # NG 이미지 저장
    save_ng_image: bool = True
    save_ok_image: bool = False


# ─────────────────────────────────────────────
# 레시피 (전체 묶음)
# ─────────────────────────────────────────────
@dataclass
class Recipe:
    name: str = "default"
    description: str = ""
    cameras: list = field(default_factory=list)          # list[CameraConfig]
    inferences: list = field(default_factory=list)       # list[InferenceConfig] (하위호환)
    tools: list = field(default_factory=list)            # list[InspectionTool]
    measurements: list = field(default_factory=list)     # list[MeasurementItem]
    ocr: OcrConfig = field(default_factory=OcrConfig)
    judgement: JudgementConfig = field(default_factory=JudgementConfig)
    px_per_mm: list = field(default_factory=list)        # list[float]
    triggers: list = field(default_factory=list)         # list[TriggerItem]

    pass  # I/O는 VehicleTypeRepository 에서 처리
