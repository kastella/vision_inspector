# Vision Inspector

오픈소스 산업용 비전 검사 시스템  
**Basler 카메라 · YOLO · OpenCV 측정 · PaddleOCR · Cognex 혼용 지원**

---

## 핵심 설계 원칙

### ★ 공통 판정 인터페이스 (Cognex 혼용 핵심)

```
[Cognex TCP 결과]  →  CognexAdapter.infer()   ─┐
[YOLO 추론 결과]   →  YoloAdapter.infer()     ─┤→ InspectionFrame → JudgementEngine
[OpenCV 측정]      →  MeasurementEngine       ─┘
```

모든 소스의 측정값은 판정 전에 **`SpcVariable`** 형식으로 정규화됩니다.  
`JudgementEngine`은 소스(Cognex/OpenCV)를 구분하지 않고  
동일한 공차 비교·누락검사·차량DB 비교를 수행합니다.

**카메라별로 엔진을 자유롭게 혼용 가능합니다:**
```toml
# CAM1: YOLO (오픈소스)
[[inferences]]
engine = "yolo"
model_path = "models/door_trim.onnx"

# CAM2: Cognex (기존 장비 재활용)
[[inferences]]
engine = "cognex"
cognex_host = "192.168.10.50"
cognex_port = 5001

# CAM3: 측정만
[[inferences]]
engine = "none"
```

---

## 디렉토리 구조

```
vision_inspector/
├── main.py                         # 진입점
├── requirements.txt
├── configs/
│   ├── app.toml                    # 전역 설정
│   └── CAR_DOOR_TRIM_A.toml       # 레시피 (현장/차종별)
├── vehicle_db/
│   └── vehicles.json               # 차량 비교 데이터
├── models/
│   └── *.onnx                      # YOLO 모델 파일
├── history/
│   ├── inspection.db               # SQLite 이력 DB
│   └── images/                     # NG 이미지
└── app/
    ├── core/
    │   ├── config.py               # 전역 앱 설정
    │   ├── recipe.py               # 레시피 데이터 모델
    │   ├── inspection_result.py    # ★ 공통 인터페이스 (SpcVariable 등)
    │   ├── pipeline.py             # ★ 검사 파이프라인 오케스트레이터
    │   └── logger.py
    ├── camera/
    │   └── manager.py              # pypylon 멀티카메라
    ├── inference/
    │   ├── adapter.py              # ★ YOLO/Cognex 어댑터
    │   └── ocr_engine.py           # PaddleOCR / EasyOCR
    ├── measurement/
    │   ├── engine.py               # OpenCV 캘리퍼/원/각도
    │   └── spc.py                  # Cp/Cpk, X̄-R 관리도
    ├── judgement/
    │   └── engine.py               # ★ OK/NG 판정 엔진
    ├── socket/
    │   └── sender.py               # ZeroMQ 소켓 송신
    ├── database/
    │   └── repository.py           # SQLAlchemy 이력 저장/조회
    └── ui/
        ├── main_window.py          # PySide6 메인 윈도우
        └── pages/
            ├── inspection_page.py  # 메인 검사 화면
            ├── setup_page.py       # 레시피/측정 설정
            └── history_page.py     # 이력 조회 + Excel
```

---

## 검사 흐름

```
1. CameraManager.grab_all()          카메라 이미지 취득
        ↓
2. InferenceAdapter.infer()          YOLO or Cognex 추론
        ↓
3. MeasurementEngine.measure()       OpenCV 캘리퍼/원 측정
        ↓
4. OcrEngine.run()                   PaddleOCR 문자 인식
        ↓
5. InspectionFrame.collect()         전체 SpcVariable 집계
        ↓                            ← ★ 이 시점에서 Cognex/OpenCV 결과 통합
6. JudgementEngine.judge()           공차체크 → 누락검사 → 차량DB비교
        ↓
7. InspectionRepository.save()       SQLite 이력 저장
        ↓
8. SocketSender.send()               ZeroMQ JSON 송신
        ↓
9. UI 업데이트                        검사 화면 갱신
```

---

## 빠른 시작

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. __init__.py 생성
python scripts/init_packages.py

# 3. 실행 (pypylon 없으면 더미 카메라로 동작)
python main.py
```

## 빌드 (배포)

```bash
pip install nuitka

# Mac
python scripts/build.py --platform mac

# Windows
python scripts/build.py --platform win
```

---

## Cognex 연동 방법

1. Cognex VisionPro 스크립트에서 검사 결과를 다음 JSON 형식으로 TCP 송신:

```json
{
  "result": "Pass",
  "detections": [
    {"class": "BOLT", "score": 0.98, "bbox": [100, 200, 300, 400]}
  ],
  "measurements": [
    {"id": "M1", "name": "가로폭", "value_mm": 48.2,
     "nominal_mm": 48.0, "upper_tol": 0.5, "lower_tol": 0.5}
  ],
  "ocr": [{"text": "A1B2-3456", "score": 0.99}]
}
```

2. 레시피 TOML에서 해당 카메라의 `engine = "cognex"` 설정

3. 이후 판정·이력·소켓 송신은 YOLO와 완전히 동일하게 처리됨

---

## 소켓 수신 예제 (외부 시스템)

```python
import zmq, json

ctx = zmq.Context()
sock = ctx.socket(zmq.SUB)
sock.connect("tcp://192.168.1.100:5555")
sock.setsockopt(zmq.SUBSCRIBE, b"")

while True:
    data = json.loads(sock.recv())
    print(data["final_result"], data["spc_variables"])
```
