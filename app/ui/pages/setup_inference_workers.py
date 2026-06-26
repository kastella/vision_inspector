"""
app/ui/pages/setup_inference_workers.py
설정 화면(SetupPage)의 수동 검사용 추론 워커.

· _InferWorker      — ONNX(YOLO) 단일 이미지 추론 워커
· _AdapterWorker    — OCR/barcode/blob 등 비-YOLO 엔진 워커 (엔진 캐시 지원)

원래 setup_page.py 안에 있던 자립 클래스들을 가독성을 위해 분리했다.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal


class _InferWorker(QObject):
    """선택한 툴 설정으로 단일 이미지 추론 후 결과 반환"""
    done = Signal(object, list, str)  # overlay_np, detections, verdict
    error = Signal(str)
    finished = Signal()

    def __init__(self, model_path: str, img_path: str,
                 conf: float, iou: float, device: str,
                 ok_classes: list[str]):
        super().__init__()
        self.model_path = model_path
        self.img_path   = img_path
        self.conf       = conf
        self.iou        = iou
        self.device     = device
        self.ok_classes = ok_classes

    def run(self):
        try:
            import cv2

            if not self.model_path.lower().endswith(".onnx"):
                self.error.emit("ONNX 모델(.onnx)만 지원됩니다.")
                return

            raw = np.frombuffer(Path(self.img_path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                self.error.emit("이미지를 읽을 수 없습니다.")
                return

            from app.inference.adapter import OnnxAdapter
            from app.core.recipe import InferenceConfig
            from app.core.inspection_result import CameraFrame
            cfg = InferenceConfig(
                engine="yolo",
                model_path=self.model_path,
                device=self.device,
                confidence_threshold=self.conf,
                iou_threshold=self.iou,
            )
            adapter = OnnxAdapter(cfg, camera_index=0)
            ok = adapter.load()
            if not ok:
                self.error.emit(f"ONNX 모델 로드 실패: {self.model_path}")
                return
            frame = adapter.infer(
                img, CameraFrame(camera_index=0, camera_label="setup", image=img)
            )
            dets = frame.detections
            overlay = img.copy()
            detections = []
            top_cls = None

            for d in dets:
                cls_name, conf_val = d.class_name, d.confidence
                x1, y1, x2, y2 = d.bbox_px
                detections.append((cls_name, conf_val, x1, y1, x2, y2))
                is_ok = not self.ok_classes or cls_name in self.ok_classes
                color = (0, 200, 0) if is_ok else (0, 0, 220)
                if d.source == "classify":
                    cv2.putText(overlay, f"{cls_name}  {conf_val:.2f}",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                else:
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(overlay, f"{cls_name} {conf_val:.2f}",
                                (x1, max(y1 - 6, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
                if top_cls is None:
                    top_cls = cls_name

            if not self.ok_classes:
                verdict = "판정 기준 없음"
            elif top_cls and top_cls in self.ok_classes:
                verdict = "OK"
            else:
                verdict = f"NG  (검출: {top_cls or '없음'})"

            self.done.emit(overlay, detections, verdict)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()


class _AdapterWorker(QObject):
    """딥러닝 이외의 엔진(OCR, barcode, blob 등) 수동 검사 워커.
    loaded_engine: 외부에서 이미 로드된 엔진 — None이면 내부에서 로드.
    """
    done     = Signal(object, list, str)
    error    = Signal(str)
    finished = Signal()

    def __init__(self, tool, img_path: str, loaded_engine=None):
        super().__init__()
        self.tool          = tool
        self.img_path      = img_path
        self.loaded_engine = loaded_engine   # 캐시된 엔진 (없으면 None)

    def run(self):
        try:
            import cv2
            from app.core.inspection_result import CameraFrame

            raw = np.frombuffer(Path(self.img_path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                self.error.emit("이미지를 읽을 수 없습니다.")
                return

            t = self.tool
            cam_frame = CameraFrame(camera_index=0, camera_label="manual", image=img)

            # ── OCR 툴 전용 경로 ──────────────────────────
            if t.engine == "ocr":
                engine = self.loaded_engine   # 캐시 엔진 사용

                if engine is None:
                    # 캐시 없음 → 새로 로드
                    from app.inference.ocr_engine import OcrEngine
                    from app.core.recipe import OcrConfig
                    kv = {item.split("=")[0].strip(): item.split("=", 1)[1].strip()
                          for item in t.ok_classes if "=" in item}
                    ocr_cfg = OcrConfig(
                        enabled=True,
                        engine=kv.get("engine", "easyocr"),
                        lang=kv.get("lang", "korean"),
                        pattern=kv.get("pattern", ""),
                        roi=[int(kv.get("roi_x", 0)), int(kv.get("roi_y", 0)),
                             int(kv.get("roi_w", 0)), int(kv.get("roi_h", 0))],
                        model_id=kv.get("model_id", "Qwen/Qwen3-VL-8B-Instruct"),
                        quantize=kv.get("quantize", "0") == "1",
                        camera_index=0,
                    )
                    engine = OcrEngine(ocr_cfg)
                    try:
                        engine.load()
                    except ModuleNotFoundError as _mod_err:
                        _pkg_hint = {
                            "transformers": "pip install transformers accelerate",
                            "paddleocr":    "pip install paddleocr paddlepaddle",
                            "easyocr":      "pip install easyocr",
                            "torch":        "pip install torch",
                        }.get(_mod_err.name or "", f"pip install {_mod_err.name}")
                        raise RuntimeError(
                            f"[{ocr_cfg.engine}] 필수 패키지 없음: {_mod_err.name}\n\n"
                            f"설치 명령:\n  {_pkg_hint}"
                        ) from _mod_err
                    except Exception as _load_err:
                        raise RuntimeError(
                            f"OCR 엔진 로드 오류 [{ocr_cfg.engine}]: {_load_err}"
                        ) from _load_err
                    if engine._ocr is None and engine._backend is None:
                        raise RuntimeError(
                            f"OCR 엔진 '{ocr_cfg.engine}' 초기화 실패.\n"
                            f"로그에서 상세 오류를 확인하거나 패키지를 재설치하세요."
                        )
                    # 로드된 엔진을 시그널로 돌려줘서 캐시에 저장
                    self.loaded_engine = engine

                cam_frame = engine.run(img, cam_frame)
                # unload 하지 않음 — 캐시로 재사용

                overlay = img
                if cam_frame.ocr_items:
                    detections = [(o.text, o.confidence, 0, 0, 0, 0)
                                  for o in cam_frame.ocr_items]
                    verdict = "OK  " + " | ".join(o.text for o in cam_frame.ocr_items)
                else:
                    detections = []
                    verdict = "NG  (텍스트 미검출)"

            # ── 기타 어댑터 기반 엔진 ─────────────────────
            else:
                from app.inference.adapter import create_adapter
                from app.core.recipe import InferenceConfig

                inf_cfg = InferenceConfig(
                    engine=t.engine,
                    model_path=getattr(t, "model_path", ""),
                    confidence_threshold=t.confidence_threshold,
                    iou_threshold=t.iou_threshold,
                    device=t.device,
                    roi=list(getattr(t, "roi", [])),
                    ok_classes=list(t.ok_classes),
                )
                adapter = self.loaded_engine
                if adapter is None:
                    adapter = create_adapter(inf_cfg, camera_index=0)
                    adapter.load()
                    self.loaded_engine = adapter
                cam_frame = adapter.infer(img, cam_frame)
                # unload 하지 않음 — 캐시로 재사용

                overlay = cam_frame.result_image if cam_frame.result_image is not None else img
                detections = [(d.class_name, d.confidence,
                               *d.bbox_px) for d in cam_frame.detections]
                verdict = "OK" if cam_frame.detections else "NG  (미검출)"

            self.done.emit(overlay, detections, verdict)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()
