"""
app/ui/pages/setup_page.py
레시피 설정 화면 — 측정 캘리퍼 드래그 설정 포함
"""
from __future__ import annotations
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListView,
    QListWidgetItem, QStackedWidget, QLabel, QPushButton,
    QFormLayout, QLineEdit, QDoubleSpinBox, QCheckBox,
    QComboBox, QSpinBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QSplitter, QFrame, QMessageBox, QFileDialog,
    QScrollArea, QTextEdit, QSizePolicy, QAbstractItemView,
)
from PySide6.QtCore import Qt, Signal, QThread, QObject, QRect, QPoint, QEvent
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont
import numpy as np

from app.core.recipe import Recipe, MeasurementItem, CameraConfig


# ── 수동 검사 추론 워커 ─────────────────────────────────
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
            from ultralytics import YOLO
            import cv2

            model = YOLO(self.model_path)
            raw = np.frombuffer(Path(self.img_path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                self.error.emit("이미지를 읽을 수 없습니다.")
                return

            # ultralytics는 "auto" 미지원 → 빈 문자열로 자동 감지
            device = "" if self.device == "auto" else self.device
            results = model.predict(
                img,
                conf=self.conf,
                iou=self.iou,
                device=device,
                verbose=False,
            )
            r = results[0]
            overlay = img.copy()
            detections = []

            if r.boxes is not None and len(r.boxes):
                # Detection task
                names = model.names
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = names[cls_id]
                    conf_val = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    detections.append((cls_name, conf_val, x1, y1, x2, y2))
                    ok = not self.ok_classes or cls_name in self.ok_classes
                    color = (0, 200, 0) if ok else (0, 0, 220)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(overlay, f"{cls_name} {conf_val:.2f}",
                                (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
                top_cls = detections[0][0] if detections else None
            elif r.probs is not None:
                # Classification task
                names = model.names
                top_idx = int(r.probs.top1)
                top_conf = float(r.probs.top1conf)
                top_cls = names[top_idx]
                detections.append((top_cls, top_conf, 0, 0, 0, 0))
                ok = not self.ok_classes or top_cls in self.ok_classes
                color = (0, 200, 0) if ok else (0, 0, 220)
                cv2.putText(overlay, f"{top_cls}  {top_conf:.2f}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            else:
                top_cls = None

            # 판정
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
    """YOLO 이외의 엔진(OCR, barcode, blob 등) 수동 검사 워커.
    loaded_engine: 외부에서 이미 로드된 엔진 — None이면 내부에서 로드.
    """
    done     = Signal(object, list, str)
    error    = Signal(str)
    finished = Signal()

    def __init__(self, tool, img_path: str, px_per_mm: float = 1.0,
                 loaded_engine=None):
        super().__init__()
        self.tool          = tool
        self.img_path      = img_path
        self.px_per_mm     = px_per_mm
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
                    px_per_mm=self.px_per_mm,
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


def _run_adapter_sync(tool, img_path: str, px_per_mm: float):
    """
    OCR / barcode / blob 등 어댑터 엔진을 메인 스레드에서 동기 실행.
    결과: (overlay_np, detections, verdict)
    예외 발생 시 그대로 raise → 호출 측에서 팝업 처리.
    """
    import cv2
    from pathlib import Path as _Path
    from app.core.inspection_result import CameraFrame

    raw = _Path(img_path).read_bytes()
    img = cv2.imdecode(
        __import__("numpy").frombuffer(raw, dtype=__import__("numpy").uint8),
        cv2.IMREAD_COLOR,
    )
    if img is None:
        raise ValueError("이미지를 읽을 수 없습니다.")

    cam_frame = CameraFrame(camera_index=0, camera_label="manual", image=img)
    t = tool

    if t.engine == "ocr":
        from app.inference.ocr_engine import OcrEngine
        from app.core.recipe import OcrConfig

        kv = {item.split("=")[0].strip(): item.split("=", 1)[1].strip()
              for item in t.ok_classes if "=" in item}
        ocr_cfg = OcrConfig(
            enabled=True,
            engine=kv.get("engine", "easyocr"),
            lang=kv.get("lang", "korean"),
            roi=[int(kv.get("roi_x", 0)), int(kv.get("roi_y", 0)),
                 int(kv.get("roi_w", 0)), int(kv.get("roi_h", 0))],
            model_id=kv.get("model_id", "Qwen/Qwen3-VL-8B-Instruct"),
            quantize=kv.get("quantize", "0") == "1",
            camera_index=0,
        )
        import os
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        eng = OcrEngine(ocr_cfg)
        eng.load()
        if eng._ocr is None and eng._backend is None:
            raise ImportError(
                f"OCR 엔진 '{ocr_cfg.engine}' 로드 실패.\n"
                f"로그 패널에서 에러 내용을 확인하거나 아래 패키지를 설치하세요:\n\n"
                f"  paddleocr  →  pip install paddleocr paddlepaddle\n"
                f"  easyocr    →  pip install easyocr\n"
                f"  qwen3vl    →  pip install transformers torch"
            )
        cam_frame = eng.run(img, cam_frame)
        eng.unload()

        overlay = img
        if cam_frame.ocr_items:
            detections = [(o.text, o.confidence, 0, 0, 0, 0)
                          for o in cam_frame.ocr_items]
            verdict = "OK  " + " | ".join(o.text for o in cam_frame.ocr_items)
        else:
            detections = []
            verdict = "NG  (텍스트 미검출)"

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
            px_per_mm=px_per_mm,
        )
        adapter = create_adapter(inf_cfg, camera_index=0)
        adapter.load()
        cam_frame = adapter.infer(img, cam_frame)
        adapter.unload()

        overlay = cam_frame.result_image if cam_frame.result_image is not None else img
        detections = [(d.class_name, d.confidence, *d.bbox_px)
                      for d in cam_frame.detections]
        verdict = "OK" if cam_frame.detections else "NG  (미검출)"

    return overlay, detections, verdict


class _InteractiveView(QWidget):
    """
    줌·팬·핀치 + 선/사각형 드로잉을 지원하는 인터랙티브 뷰어.
    · 스크롤 휠 / 두 손가락 트랙패드: 줌
    · 핀치 (macOS): ZoomNativeGesture
    · none 모드 — 좌클릭 드래그: 패닝
    · line/rect 모드 — 좌클릭 드래그: 도형 그리기, 우클릭 드래그: 패닝
    · 더블클릭: 줌·패닝 리셋
    shape_done(mode, [x1,y1,x2,y2]) — 이미지 좌표계로 방출.
    """
    shape_done = Signal(str, list)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_AcceptTouchEvents, True)

        self._pix: QPixmap | None = None
        self._orig_w = 1
        self._orig_h = 1

        # 줌/팬 상태
        self._zoom: float = 1.0
        self._pan:  QPoint = QPoint(0, 0)
        self._offset: QPoint = QPoint(0, 0)   # 계산된 이미지 좌상단 위치
        self._eff_scale: float = 1.0           # base_scale * zoom

        # 패닝 드래그
        self._pan_start: QPoint | None = None
        self._pan_base:  QPoint = QPoint(0, 0)

        # 도형 드로잉
        self._mode = "none"
        self._drawing = False
        self._draw_start: tuple | None = None
        self._draw_end:   tuple | None = None
        self._existing: list | None = None

    # ── 공개 API ──────────────────────────────────
    def set_mode(self, mode: str, existing_coords: list | None = None):
        self._mode = mode
        self._existing = existing_coords if existing_coords and len(existing_coords) == 4 else None
        self._drawing = False
        self._draw_start = self._draw_end = None
        self.setCursor(Qt.CrossCursor if mode != "none" else Qt.ArrowCursor)
        self.update()

    def set_cv2(self, img: np.ndarray):
        h, w = img.shape[:2]
        rgb  = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self._pix = QPixmap.fromImage(qimg)
        self._orig_w, self._orig_h = w, h
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        self.update()

    def set_path(self, path: str):
        pix = QPixmap(path)
        if pix.isNull():
            import cv2
            raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None:
                self.set_cv2(img)
            return
        self._pix = pix
        self._orig_w = pix.width()
        self._orig_h = pix.height()
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        self.update()

    # ── 좌표 변환 (줌/팬 반영) ───────────────────
    def _d2i(self, px: int, py: int) -> tuple[int, int]:
        s = max(self._eff_scale, 1e-6)
        ix = int((px - self._offset.x()) / s)
        iy = int((py - self._offset.y()) / s)
        return max(0, min(ix, self._orig_w - 1)), max(0, min(iy, self._orig_h - 1))

    def _i2d(self, ix: int, iy: int) -> tuple[int, int]:
        s = self._eff_scale
        return int(ix * s) + self._offset.x(), int(iy * s) + self._offset.y()

    # ── 줌 ───────────────────────────────────────
    def _apply_zoom(self, factor: float, pos: QPoint):
        if not self._pix:
            return
        new_zoom = max(0.1, min(30.0, self._zoom * factor))
        fw = self.width()  / max(self._orig_w, 1)
        fh = self.height() / max(self._orig_h, 1)
        base = min(fw, fh)
        old_s = base * self._zoom
        new_s = base * new_zoom
        img_x = (pos.x() - self._offset.x()) / max(old_s, 1e-6)
        img_y = (pos.y() - self._offset.y()) / max(old_s, 1e-6)
        nsw = max(1, int(self._orig_w * new_s))
        nsh = max(1, int(self._orig_h * new_s))
        self._pan = QPoint(
            pos.x() - int(img_x * new_s) - (self.width()  - nsw) // 2,
            pos.y() - int(img_y * new_s) - (self.height() - nsh) // 2,
        )
        self._zoom = new_zoom
        self.update()

    # ── 마우스 이벤트 ─────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._pix:
            if self._mode == "none":
                self._pan_start = e.position().toPoint()
                self._pan_base  = QPoint(self._pan)
                self.setCursor(Qt.OpenHandCursor)
            else:
                self._drawing    = True
                self._draw_start = self._draw_end = (e.pos().x(), e.pos().y())
                self.update()
        elif e.button() == Qt.RightButton and self._pix:
            # 우클릭 = 패닝 (도형 모드에서도)
            self._pan_start = e.position().toPoint()
            self._pan_base  = QPoint(self._pan)
            self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._pan_start:
            self.setCursor(Qt.ClosedHandCursor)
            self._pan = self._pan_base + (e.position().toPoint() - self._pan_start)
            self.update()
        elif self._drawing:
            self._draw_end = (e.pos().x(), e.pos().y())
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() in (Qt.LeftButton, Qt.RightButton) and self._pan_start:
            self._pan_start = None
            self.setCursor(Qt.CrossCursor if self._mode != "none" else Qt.ArrowCursor)
        if e.button() == Qt.LeftButton and self._drawing:
            self._draw_end = (e.pos().x(), e.pos().y())
            self._drawing  = False
            x1, y1 = self._d2i(*self._draw_start)
            x2, y2 = self._d2i(*self._draw_end)
            self._existing = [x1, y1, x2, y2]
            self.shape_done.emit(self._mode, [x1, y1, x2, y2])
            self.update()

    def fit(self):
        """이미지를 뷰에 맞게 자동 조정 (zoom=1, pan=0)"""
        self._zoom = 1.0
        self._pan  = QPoint(0, 0)
        self.update()

    def showEvent(self, e):
        """위젯이 처음 표시될 때 이미지 센터 맞춤."""
        super().showEvent(e)
        if self._pix:
            self._zoom = 1.0
            self._pan  = QPoint(0, 0)
            self.update()

    def resizeEvent(self, e):
        """크기 변경 시에도 센터 유지 (pan=0 이면 자동 센터)."""
        super().resizeEvent(e)
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.fit()

    def wheelEvent(self, e):
        if not self._pix:
            return
        delta = e.angleDelta().y()
        if delta == 0:
            return
        self._apply_zoom(1.15 if delta > 0 else 1 / 1.15,
                         e.position().toPoint())
        e.accept()

    def event(self, e):
        if e.type() == QEvent.Type.NativeGesture:
            try:
                from PySide6.QtCore import Qt as _Qt
                if e.gestureType() == _Qt.NativeGestureType.ZoomNativeGesture:
                    self._apply_zoom(1.0 + e.value(), e.position().toPoint())
                    return True
            except Exception:
                pass
        return super().event(e)

    # ── 렌더링 ────────────────────────────────────
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(13, 17, 23))

        if not self._pix or self._pix.isNull():
            p.setPen(QPen(QColor(85, 85, 85)))
            p.setFont(QFont("Arial", 13))
            p.drawText(self.rect(), Qt.AlignCenter, "이미지 없음")
            p.end()
            return

        fw = self.width()  / max(self._orig_w, 1)
        fh = self.height() / max(self._orig_h, 1)
        self._eff_scale = min(fw, fh) * self._zoom
        sw = max(1, int(self._orig_w * self._eff_scale))
        sh = max(1, int(self._orig_h * self._eff_scale))
        ox = (self.width()  - sw) // 2 + self._pan.x()
        oy = (self.height() - sh) // 2 + self._pan.y()
        self._offset = QPoint(ox, oy)

        pix = self._pix.scaled(sw, sh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        p.drawPixmap(ox, oy, pix)

        # 줌 퍼센트
        if abs(self._zoom - 1.0) > 0.01:
            p.setPen(QPen(QColor(200, 200, 200, 200)))
            p.setFont(QFont("Arial", 10))
            p.drawText(8, self.height() - 8, f"{self._zoom * 100:.0f}%")

        p.setRenderHint(QPainter.Antialiasing)

        def _draw_line(d1, d2, color):
            p.setPen(QPen(QColor(color), 2))
            p.drawLine(d1[0], d1[1], d2[0], d2[1])
            for pt in (d1, d2):
                p.setBrush(QColor(color))
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPoint(*pt), 5, 5)
                p.setPen(QPen(QColor(color), 2))

        def _draw_rect(d1, d2, color):
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(color), 2, Qt.DashLine))
            p.drawRect(min(d1[0], d2[0]), min(d1[1], d2[1]),
                       abs(d2[0] - d1[0]), abs(d2[1] - d1[1]))

        if self._existing:
            x1, y1, x2, y2 = self._existing
            d1, d2 = self._i2d(x1, y1), self._i2d(x2, y2)
            if self._mode == "line":
                _draw_line(d1, d2, "#00dc64")
            elif self._mode in ("rect",):
                _draw_rect(d1, d2, "#ffc800")

        if self._drawing and self._draw_start and self._draw_end:
            if self._mode == "line":
                _draw_line(self._draw_start, self._draw_end, "#00dc64")
            else:
                _draw_rect(self._draw_start, self._draw_end, "#ffc800")

        p.end()


class SetupPage(QWidget):
    vehicle_type_saved            = Signal(object)  # VehicleType
    vehicle_type_switch_requested = Signal(str)     # vt_id
    # 하위호환 alias
    recipe_saved            = vehicle_type_saved
    recipe_switch_requested = vehicle_type_switch_requested

    def __init__(self, vehicle_type, parent=None):
        super().__init__(parent)
        from app.core.vehicle_type import VehicleType as _VT
        if isinstance(vehicle_type, _VT):
            self._active_vt = vehicle_type
            self.recipe = vehicle_type.to_recipe()
        else:
            # 구버전 Recipe 전달 호환
            self._active_vt = None
            self.recipe = vehicle_type
        self._infer_thread: QThread | None = None
        self._infer_worker = None
        self._last_browse_dir: str = ""   # 마지막으로 열었던 폴더 기억
        # 엔진 캐시 — 설정이 같으면 재로드 없이 재사용
        self._cached_engine = None        # OcrEngine | BaseInferenceAdapter
        self._cached_engine_key: str = ""
        self._build_ui()
        self.load_recipe(self.recipe)

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)

        # 좌측 탭 네비게이션
        self._nav = QListWidget()
        self._nav.setFixedWidth(160)
        self._nav.setStyleSheet(
            "QListWidget{border:none; border-right:1px solid #333;}"
            "QListWidget::item{padding:10px 16px; font-size:13px;}"
            "QListWidget::item:selected{background:#2a2a3a; color:#aaa9fc;}"
        )
        for item_text in [
            "🚗  차종",
            "📷  카메라",
            "🔍  검사 설정",
            "📏  측정/캘리퍼",
            "⚡  트리거",
            "✅  판정 조건",
            "🔌  소켓/출력",
        ]:
            self._nav.addItem(QListWidgetItem(item_text))
        self._nav.setCurrentRow(0)

        # 우측 스택 패널
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_vehicle_type_panel())  # 0
        self._stack.addWidget(self._build_camera_panel())        # 1
        self._stack.addWidget(self._build_inspect_panel())       # 2
        self._stack.addWidget(self._build_measurement_panel())   # 3
        self._stack.addWidget(self._build_trigger_panel())       # 4
        self._stack.addWidget(self._build_judgement_panel())     # 5
        self._stack.addWidget(self._build_socket_panel())        # 6

        self._nav.currentRowChanged.connect(self._stack.setCurrentIndex)

        layout.addWidget(self._nav)
        layout.addWidget(self._stack)

    def _build_vehicle_type_panel(self) -> QWidget:
        from app.ui.pages.vehicle_type_page import VehicleTypePage
        self._vehicle_type_page = VehicleTypePage()
        self._vehicle_type_page.vehicle_type_switch_requested.connect(
            self.vehicle_type_switch_requested
        )
        return self._vehicle_type_page

    def select_by_vin(self, vin: str):
        """main_window에서 VIN 감지 시 호출"""
        self._vehicle_type_page.select_by_vin(vin)

    # ─────────────────────────────────────────
    # 측정/캘리퍼 패널 (핵심)
    # ─────────────────────────────────────────
    def _build_measurement_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(16, 16, 16, 16)

        # 도구 선택 툴바
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("도구:"))
        self._tool_combo = QComboBox()
        self._tool_combo.addItems(["캘리퍼", "원/홀", "각도"])
        toolbar.addWidget(self._tool_combo)
        toolbar.addSpacing(16)
        self._btn_add_measure = QPushButton("+ 항목 추가")
        self._btn_del_measure = QPushButton("선택 삭제")
        self._btn_calibrate = QPushButton("캘리브레이션")
        toolbar.addWidget(self._btn_add_measure)
        toolbar.addWidget(self._btn_del_measure)
        toolbar.addWidget(self._btn_calibrate)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        # 측정 항목 테이블
        self._measure_table = QTableWidget()
        self._measure_table.setColumnCount(8)
        self._measure_table.setHorizontalHeaderLabels([
            "ID", "이름", "유형", "기준(mm)",
            "상한공차", "하한공차", "SPC", "카메라"
        ])
        self._measure_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self._measure_table.setSelectionBehavior(
            QTableWidget.SelectRows
        )
        self._measure_table.setMaximumHeight(200)
        layout.addWidget(self._measure_table)

        # 선택 항목 상세 편집
        detail_frame = QFrame()
        detail_frame.setFrameShape(QFrame.StyledPanel)
        detail_layout = QFormLayout(detail_frame)
        detail_layout.setContentsMargins(12, 12, 12, 12)

        self._me_id = QLineEdit()
        self._me_name = QLineEdit()
        self._me_nominal = QDoubleSpinBox()
        self._me_nominal.setRange(0, 9999)
        self._me_nominal.setDecimals(3)
        self._me_upper = QDoubleSpinBox()
        self._me_upper.setRange(0, 100)
        self._me_upper.setDecimals(3)
        self._me_lower = QDoubleSpinBox()
        self._me_lower.setRange(0, 100)
        self._me_lower.setDecimals(3)
        self._me_spc = QCheckBox("SPC 활성화")
        self._me_cam = QSpinBox()
        self._me_cam.setRange(0, 3)

        detail_layout.addRow("ID:", self._me_id)
        detail_layout.addRow("이름:", self._me_name)
        detail_layout.addRow("기준값 (mm):", self._me_nominal)
        detail_layout.addRow("상한 공차:", self._me_upper)
        detail_layout.addRow("하한 공차:", self._me_lower)
        detail_layout.addRow("카메라 인덱스:", self._me_cam)
        detail_layout.addRow("", self._me_spc)

        layout.addWidget(detail_frame)

        # 저장 버튼
        btn_row = QHBoxLayout()
        self._btn_apply_measure = QPushButton("적용")
        self._btn_save = QPushButton("레시피 저장")
        self._btn_save.setStyleSheet(
            "background:#2a3a7a; color:#aaa9fc; font-weight:500; padding:6px 20px;"
        )
        btn_row.addStretch()
        btn_row.addWidget(self._btn_apply_measure)
        btn_row.addWidget(self._btn_save)
        layout.addLayout(btn_row)

        # 연결
        self._btn_add_measure.clicked.connect(self._add_measure_item)
        self._btn_del_measure.clicked.connect(self._del_measure_item)
        self._btn_apply_measure.clicked.connect(self._apply_measure_edit)
        self._btn_save.clicked.connect(self._save_recipe)
        self._measure_table.currentItemChanged.connect(
            lambda cur, _: self._on_measure_row_selected(self._measure_table.row(cur)) if cur else None
        )

        return w

    def _build_camera_panel(self) -> QWidget:
        """카메라 하드웨어 설정 전용 (시리얼·트리거·해상도 등)"""
        return self._build_camera_hardware_pane()

    def _build_camera_hardware_pane(self) -> QWidget:
        """카메라 하드웨어 설정: 시리얼·트리거·노출·해상도 등"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # ── 카메라 선택 콤보박스 ──────────────────
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("카메라:"))
        self._cam_combo = QComboBox()
        self._cam_combo.setMinimumWidth(200)
        self._cam_combo.currentIndexChanged.connect(self._on_cam_changed)
        sel_row.addWidget(self._cam_combo, stretch=1)
        btn_cam_add = QPushButton("+ 추가")
        btn_cam_add.setFixedWidth(60)
        btn_cam_add.clicked.connect(self._cam_add)
        btn_cam_del = QPushButton("삭제")
        btn_cam_del.setFixedWidth(50)
        btn_cam_del.clicked.connect(self._cam_del)
        sel_row.addWidget(btn_cam_add)
        sel_row.addWidget(btn_cam_del)
        outer.addLayout(sel_row)

        # ── 카메라 설정 폼 ────────────────────────
        cam_frame = QFrame()
        cam_frame.setFrameShape(QFrame.StyledPanel)
        form = QFormLayout(cam_frame)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self._cam_label    = QLineEdit()
        self._cam_serial   = QLineEdit()
        self._cam_serial.setPlaceholderText("비워두면 첫 번째 카메라")
        self._cam_exposure = QDoubleSpinBox()
        self._cam_exposure.setRange(1, 1_000_000)
        self._cam_exposure.setDecimals(1)
        self._cam_exposure.setSuffix(" µs")
        self._cam_exposure.setValue(10000)
        self._cam_gain = QDoubleSpinBox()
        self._cam_gain.setRange(0, 48)
        self._cam_gain.setDecimals(1)
        self._cam_gain.setSuffix(" dB")
        self._cam_width  = QSpinBox()
        self._cam_width.setRange(1, 16384)
        self._cam_width.setValue(1920)
        self._cam_height = QSpinBox()
        self._cam_height.setRange(1, 16384)
        self._cam_height.setValue(1080)
        self._cam_offset_x = QSpinBox()
        self._cam_offset_x.setRange(0, 16384)
        self._cam_offset_y = QSpinBox()
        self._cam_offset_y.setRange(0, 16384)
        self._cam_trigger = QComboBox()
        self._cam_trigger.addItems(["software", "hardware"])
        self._cam_enabled = QCheckBox("활성화")
        self._cam_enabled.setChecked(True)
        self._cam_use_measurement = QCheckBox("측정/캘리퍼")
        self._cam_use_ocr         = QCheckBox("OCR")
        self._cam_ocr_target = QCheckBox("차대번호 조회 OCR 카메라로 지정")
        self._cam_ocr_target.setStyleSheet("color:#aaa9fc; font-weight:500;")

        res_row = QHBoxLayout()
        res_row.addWidget(self._cam_width)
        res_row.addWidget(QLabel("×"))
        res_row.addWidget(self._cam_height)

        off_row = QHBoxLayout()
        off_row.addWidget(QLabel("X:"))
        off_row.addWidget(self._cam_offset_x)
        off_row.addWidget(QLabel("Y:"))
        off_row.addWidget(self._cam_offset_y)

        insp_row = QHBoxLayout()
        insp_row.addWidget(self._cam_use_measurement)
        insp_row.addWidget(self._cam_use_ocr)
        insp_row.addStretch()

        form.addRow("라벨:",        self._cam_label)
        form.addRow("시리얼 번호:", self._cam_serial)
        form.addRow("노출 시간:",   self._cam_exposure)
        form.addRow("게인:",        self._cam_gain)
        form.addRow("해상도 (px):", res_row)
        form.addRow("오프셋 (px):", off_row)
        form.addRow("트리거 모드:", self._cam_trigger)
        form.addRow("",             self._cam_enabled)
        form.addRow("검사 항목:",   insp_row)
        form.addRow("",             self._cam_ocr_target)

        outer.addWidget(cam_frame)

        # ── 캘리브레이션 섹션 ─────────────────────
        calib_frame = QFrame()
        calib_frame.setFrameShape(QFrame.StyledPanel)
        calib_form = QFormLayout(calib_frame)
        calib_form.setContentsMargins(12, 10, 12, 10)
        calib_form.setSpacing(7)

        calib_hdr = QLabel("캘리브레이션 (px/mm)")
        calib_hdr.setStyleSheet("font-size:12px; font-weight:600; color:#aaa9fc;")
        calib_form.addRow(calib_hdr)

        # 렌즈 스펙 자동 계산
        self._cam_focal = QDoubleSpinBox()
        self._cam_focal.setRange(0, 9999); self._cam_focal.setDecimals(2)
        self._cam_focal.setSuffix(" mm"); self._cam_focal.setSpecialValueText("미설정")

        self._cam_sensor_w = QDoubleSpinBox()
        self._cam_sensor_w.setRange(0, 999); self._cam_sensor_w.setDecimals(3)
        self._cam_sensor_w.setSuffix(" mm"); self._cam_sensor_w.setSpecialValueText("미설정")

        self._cam_wd = QDoubleSpinBox()
        self._cam_wd.setRange(0, 99999); self._cam_wd.setDecimals(1)
        self._cam_wd.setSuffix(" mm"); self._cam_wd.setSpecialValueText("미설정")

        btn_auto_calc = QPushButton("자동 계산")
        btn_auto_calc.setFixedWidth(80)
        btn_auto_calc.clicked.connect(self._calib_auto_calc)

        self._cam_px_per_mm = QDoubleSpinBox()
        self._cam_px_per_mm.setRange(0, 99999); self._cam_px_per_mm.setDecimals(4)
        self._cam_px_per_mm.setSuffix(" px/mm"); self._cam_px_per_mm.setSpecialValueText("미설정")

        btn_manual_calib = QPushButton("참조물 캘리브레이션…")
        btn_manual_calib.clicked.connect(self._calib_manual)

        calc_row = QHBoxLayout()
        calc_row.addWidget(self._cam_px_per_mm, stretch=1)
        calc_row.addWidget(btn_auto_calc)

        calib_form.addRow("초점거리:",  self._cam_focal)
        calib_form.addRow("센서 폭:",   self._cam_sensor_w)
        calib_form.addRow("작업거리:",  self._cam_wd)
        calib_form.addRow("px/mm:",     calc_row)
        calib_form.addRow("",           btn_manual_calib)

        outer.addWidget(calib_frame)

        # ── 더미 이미지 ──────────────────────────
        dummy_frame = QFrame()
        dummy_frame.setFrameShape(QFrame.StyledPanel)
        dummy_form = QFormLayout(dummy_frame)
        dummy_form.setContentsMargins(12, 10, 12, 10)
        dummy_form.setSpacing(7)
        dummy_hdr = QLabel("테스트 더미 이미지")
        dummy_hdr.setStyleSheet("font-size:12px; font-weight:600; color:#aaa9fc;")
        dummy_form.addRow(dummy_hdr)

        dummy_path_row = QHBoxLayout()
        self._cam_dummy_path = QLineEdit()
        self._cam_dummy_path.setPlaceholderText("이미지 파일 경로 (비워두면 회색 기본 이미지)")
        self._cam_dummy_path.setReadOnly(True)
        btn_dummy_browse = QPushButton("…")
        btn_dummy_browse.setFixedWidth(32)
        btn_dummy_browse.clicked.connect(self._browse_dummy_image)
        btn_dummy_clear = QPushButton("지우기")
        btn_dummy_clear.setFixedWidth(55)
        btn_dummy_clear.clicked.connect(lambda: self._cam_dummy_path.setText(""))
        dummy_path_row.addWidget(self._cam_dummy_path)
        dummy_path_row.addWidget(btn_dummy_browse)
        dummy_path_row.addWidget(btn_dummy_clear)

        dummy_form.addRow("이미지 경로:", dummy_path_row)
        outer.addWidget(dummy_frame)

        btn_row = QHBoxLayout()
        btn_cam_apply = QPushButton("카메라 적용")
        btn_cam_apply.clicked.connect(self._cam_apply)
        btn_save = QPushButton("저장")
        btn_save.setStyleSheet(
            "background:#2a3a7a; color:#aaa9fc; font-weight:500; padding:6px 20px;"
        )
        btn_save.clicked.connect(self._save_recipe)
        btn_row.addStretch()
        btn_row.addWidget(btn_cam_apply)
        btn_row.addWidget(btn_save)
        outer.addLayout(btn_row)
        outer.addStretch()

        scroll.setWidget(w)
        return scroll

    # ── 검사 설정 패널 (툴 구성 + 수동 검사) ────────
    def _build_inspect_panel(self) -> QWidget:
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_tool_config_pane())
        splitter.addWidget(self._build_manual_panel())
        splitter.setSizes([440, 580])
        return splitter

    def _build_tool_config_pane(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(8)

        # ── 카메라 지정 콤보 ──────────────────────────
        insp_cam_row = QHBoxLayout()
        insp_cam_row.addWidget(QLabel("카메라:"))
        self._insp_cam_combo = QComboBox()
        self._insp_cam_combo.setMinimumWidth(200)
        self._insp_cam_combo.currentIndexChanged.connect(self._on_insp_cam_changed)
        insp_cam_row.addWidget(self._insp_cam_combo, stretch=1)
        outer.addLayout(insp_cam_row)

        # ── 툴 목록 ──────────────────────────────────
        tool_hdr = QHBoxLayout()
        tool_lbl = QLabel("검사 툴")
        tool_lbl.setStyleSheet("font-size:12px; font-weight:600; color:#aaa9fc;")
        tool_hdr.addWidget(tool_lbl, stretch=1)
        btn_tool_add = QPushButton("+ 툴 추가")
        btn_tool_add.setFixedWidth(70)
        btn_tool_add.clicked.connect(self._tool_add)
        btn_tool_del = QPushButton("툴 삭제")
        btn_tool_del.setFixedWidth(60)
        btn_tool_del.clicked.connect(self._tool_del)
        tool_hdr.addWidget(btn_tool_add)
        tool_hdr.addWidget(btn_tool_del)
        outer.addLayout(tool_hdr)

        self._tool_list = QListWidget()
        self._tool_list.setFixedHeight(100)
        self._tool_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._tool_list.currentRowChanged.connect(self._on_tool_row_changed)
        outer.addWidget(self._tool_list)

        # ── 툴 헤더 폼 (고정: ID·이름·검사방식) ─────────
        hdr_frame = QFrame()
        hdr_frame.setFrameShape(QFrame.StyledPanel)
        hdr_form = QFormLayout(hdr_frame)
        hdr_form.setContentsMargins(10, 8, 10, 8)
        hdr_form.setSpacing(6)

        self._tool_id_edit   = QLineEdit()
        self._tool_name_edit = QLineEdit()

        self._tool_engine = QComboBox()
        # ※ 순서가 _engine_params_stack 인덱스와 일치해야 함
        self._tool_engine.addItem("딥러닝  (YOLO)",              "yolo")       # 0
        self._tool_engine.addItem("바코드 인식",                "barcode")    # 1
        self._tool_engine.addItem("캘리퍼  (치수 측정)",       "caliper")    # 2
        self._tool_engine.addItem("패턴 매칭",                 "pattern")    # 3
        self._tool_engine.addItem("블롭 검출",                 "blob")       # 4
        self._tool_engine.addItem("코그넥스 딥러닝  (vidi2)",  "cognex_dl")  # 5
        self._tool_engine.addItem("OCR 문자 인식",             "ocr")        # 6
        self._tool_engine.addItem("미사용  (검사 없음)",       "none")       # 7

        # Cognex 전용 엔진(caliper/pattern/blob/cognex_dl)은 Windows 이외 플랫폼에서 비활성화
        import sys as _sys
        if _sys.platform != "win32":
            _tip = "Windows 전용 (Cognex DLL 필요)"
            _model = self._tool_engine.model()
            for _ci in (2, 3, 4, 5):   # caliper, pattern, blob, cognex_dl
                _item = _model.item(_ci)
                _item.setEnabled(False)
                _item.setToolTip(_tip)
            del _sys, _tip, _model, _ci, _item

        hdr_form.addRow("툴 ID:",     self._tool_id_edit)
        hdr_form.addRow("이름:",      self._tool_name_edit)
        hdr_form.addRow("검사 방식:", self._tool_engine)
        outer.addWidget(hdr_frame)

        # ── 엔진별 파라미터 스택 ──────────────────────
        self._engine_params_stack = QStackedWidget()
        self._engine_params_stack.addWidget(self._build_yolo_params())       # 0
        self._engine_params_stack.addWidget(self._build_barcode_params())   # 1
        self._engine_params_stack.addWidget(self._build_caliper_params())   # 2
        self._engine_params_stack.addWidget(self._build_pattern_params())   # 3
        self._engine_params_stack.addWidget(self._build_blob_params())      # 4
        self._engine_params_stack.addWidget(self._build_cognex_dl_params()) # 5
        self._engine_params_stack.addWidget(self._build_ocr_params())       # 6
        self._engine_params_stack.addWidget(self._build_none_params())      # 7
        self._tool_engine.currentIndexChanged.connect(
            self._engine_params_stack.setCurrentIndex
        )
        self._tool_engine.currentIndexChanged.connect(
            self._on_engine_changed
        )
        outer.addWidget(self._engine_params_stack)

        # ── 공통 하단: 사양 키 + 버튼 ────────────────
        bot_frame = QFrame()
        bot_frame.setFrameShape(QFrame.StyledPanel)
        bot_form = QFormLayout(bot_frame)
        bot_form.setContentsMargins(10, 8, 10, 8)
        bot_form.setSpacing(6)
        self._tool_spec_key = QLineEdit()
        self._tool_spec_key.setPlaceholderText("차종 사양 키  (예: alc_code)")
        bot_form.addRow("사양 키:", self._tool_spec_key)
        outer.addWidget(bot_frame)

        btn_row = QHBoxLayout()
        btn_tool_apply = QPushButton("툴 적용")
        btn_tool_apply.clicked.connect(self._tool_apply)
        btn_save = QPushButton("저장")
        btn_save.setStyleSheet(
            "background:#2a3a7a; color:#aaa9fc; font-weight:500; padding:6px 20px;"
        )
        btn_save.clicked.connect(self._save_recipe)
        btn_row.addStretch()
        btn_row.addWidget(btn_tool_apply)
        btn_row.addWidget(btn_save)
        outer.addLayout(btn_row)
        outer.addStretch()

        scroll.setWidget(w)
        return scroll

    # ── 엔진별 파라미터 위젯 ─────────────────────────
    def _build_yolo_params(self) -> QWidget:
        """딥러닝 (YOLO) — 모델·신뢰도·IOU·디바이스·OK클래스"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._yolo_model_edit = QLineEdit()
        self._yolo_model_edit.setPlaceholderText("모델 파일 경로 (.onnx / .pt)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(lambda: self._browse_model_to(self._yolo_model_edit))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0,0,0,0)
        ml.addWidget(self._yolo_model_edit); ml.addWidget(btn)

        self._yolo_conf = QDoubleSpinBox()
        self._yolo_conf.setRange(0.01, 1.0); self._yolo_conf.setSingleStep(0.05)
        self._yolo_conf.setValue(0.6)
        self._yolo_iou = QDoubleSpinBox()
        self._yolo_iou.setRange(0.01, 1.0); self._yolo_iou.setSingleStep(0.05)
        self._yolo_iou.setValue(0.45)
        self._yolo_device = QComboBox()
        self._yolo_device.addItems(["auto", "cpu", "mps", "cuda"])
        self._yolo_ok_cls = QLineEdit()
        self._yolo_ok_cls.setPlaceholderText("OK 클래스 (쉼표 구분, 비우면 모두 OK)")

        f.addRow("모델 파일:", mw)
        f.addRow("신뢰도:",   self._yolo_conf)
        f.addRow("IOU:",      self._yolo_iou)
        f.addRow("디바이스:", self._yolo_device)
        f.addRow("OK 클래스:", self._yolo_ok_cls)
        return w

    def _build_barcode_params(self) -> QWidget:
        """바코드 — 허용 패턴 (정규식) 목록"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._bc_patterns = QLineEdit()
        self._bc_patterns.setPlaceholderText("^KIA,\\d{13}  (정규식, 비우면 모두 허용)")
        hint = QLabel("쉼표로 구분된 정규식 중 하나라도 매칭되면 OK")
        hint.setStyleSheet("font-size:11px; color:#666;")
        hint.setWordWrap(True)

        f.addRow("허용 패턴:", self._bc_patterns)
        f.addRow("", hint)
        return w

    def _build_caliper_params(self) -> QWidget:
        """캘리퍼 — 엣지 임계값·기준치수·공차 (ROI 선은 수동검사 뷰에서 드래그)"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._cal_roi_lbl = QLabel("—")
        self._cal_roi_lbl.setStyleSheet("font-size:11px; color:#aaa9fc;")

        self._cal_thr1 = QSpinBox()
        self._cal_thr1.setRange(1, 500); self._cal_thr1.setValue(50)
        self._cal_thr2 = QSpinBox()
        self._cal_thr2.setRange(1, 500); self._cal_thr2.setValue(150)
        self._cal_nominal = QDoubleSpinBox()
        self._cal_nominal.setRange(0, 9999); self._cal_nominal.setDecimals(3)
        self._cal_nominal.setSuffix(" mm")
        self._cal_upper = QDoubleSpinBox()
        self._cal_upper.setRange(0, 100); self._cal_upper.setDecimals(3)
        self._cal_upper.setSuffix(" mm"); self._cal_upper.setValue(0.5)
        self._cal_lower = QDoubleSpinBox()
        self._cal_lower.setRange(0, 100); self._cal_lower.setDecimals(3)
        self._cal_lower.setSuffix(" mm"); self._cal_lower.setValue(0.5)
        self._cal_subpixel = QCheckBox("서브픽셀 보간")
        self._cal_subpixel.setChecked(True)

        hint = QLabel("📌 수동검사 뷰에서 선을 드래그해 측정 선분을 설정하세요.")
        hint.setStyleSheet("font-size:11px; color:#666;")
        hint.setWordWrap(True)

        f.addRow("현재 ROI:", self._cal_roi_lbl)
        f.addRow("", hint)
        f.addRow("Canny 하한:", self._cal_thr1)
        f.addRow("Canny 상한:", self._cal_thr2)
        f.addRow("기준 치수:", self._cal_nominal)
        f.addRow("상한 공차:", self._cal_upper)
        f.addRow("하한 공차:", self._cal_lower)
        f.addRow("", self._cal_subpixel)
        return w

    def _build_pattern_params(self) -> QWidget:
        """패턴 매칭 — 템플릿 이미지·신뢰도 (ROI는 뷰에서 드래그)"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._pat_template_edit = QLineEdit()
        self._pat_template_edit.setPlaceholderText("템플릿 이미지 경로 (.png / .jpg)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(lambda: self._browse_model_to(
            self._pat_template_edit,
            "이미지 파일 (*.png *.jpg *.jpeg *.bmp)"
        ))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0,0,0,0)
        ml.addWidget(self._pat_template_edit); ml.addWidget(btn)

        self._pat_conf = QDoubleSpinBox()
        self._pat_conf.setRange(0.01, 1.0); self._pat_conf.setSingleStep(0.05)
        self._pat_conf.setValue(0.8)
        self._pat_roi_lbl = QLabel("—")
        self._pat_roi_lbl.setStyleSheet("font-size:11px; color:#aaa9fc;")

        hint = QLabel("📌 수동검사 뷰에서 영역을 드래그하면 템플릿이 자동 저장됩니다.")
        hint.setStyleSheet("font-size:11px; color:#666;")
        hint.setWordWrap(True)

        f.addRow("템플릿:", mw)
        f.addRow("일치 임계값:", self._pat_conf)
        f.addRow("현재 ROI:", self._pat_roi_lbl)
        f.addRow("", hint)
        return w

    def _build_blob_params(self) -> QWidget:
        """블롭 — ROI 안의 특정 그레이스케일 범위 픽셀 수 검사"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._blob_lo = QSpinBox()
        self._blob_lo.setRange(0, 255); self._blob_lo.setValue(0)
        self._blob_lo.setToolTip("픽셀 밝기 하한 (포함)")
        self._blob_hi = QSpinBox()
        self._blob_hi.setRange(0, 255); self._blob_hi.setValue(255)
        self._blob_hi.setToolTip("픽셀 밝기 상한 (포함)")
        self._blob_min = QSpinBox()
        self._blob_min.setRange(0, 10_000_000); self._blob_min.setValue(0)
        self._blob_min.setToolTip("OK 판정에 필요한 픽셀 수 최솟값")
        self._blob_max = QSpinBox()
        self._blob_max.setRange(0, 10_000_000); self._blob_max.setValue(1_000_000)
        self._blob_max.setToolTip("OK 판정에 허용되는 픽셀 수 최댓값")
        self._blob_roi_lbl = QLabel("—")
        self._blob_roi_lbl.setStyleSheet("font-size:11px; color:#aaa9fc;")

        hint = QLabel("📌 수동검사 뷰에서 ROI 영역을 드래그해 검사 범위를 설정하세요.")
        hint.setStyleSheet("font-size:11px; color:#666;")
        hint.setWordWrap(True)

        f.addRow("밝기 하한 (lo):",  self._blob_lo)
        f.addRow("밝기 상한 (hi):",  self._blob_hi)
        f.addRow("최소 픽셀 수:",    self._blob_min)
        f.addRow("최대 픽셀 수:",    self._blob_max)
        f.addRow("현재 ROI:",        self._blob_roi_lbl)
        f.addRow("", hint)
        return w

    def _build_cognex_dl_params(self) -> QWidget:
        """코그넥스 딥러닝 (vidi2.dll) — 런타임 데이터베이스 + 스트림/툴 이름 + OK 클래스"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        # 런타임 데이터베이스 경로
        ml = QHBoxLayout()
        self._cdl_model_edit = QLineEdit()
        self._cdl_model_edit.setPlaceholderText("ViDi 런타임 데이터베이스 경로 (.vidb 또는 폴더)")
        btn = QPushButton("…")
        btn.setFixedWidth(28)
        btn.clicked.connect(lambda: self._browse_model_to(
            self._cdl_model_edit,
            "ViDi 런타임 DB (*.vidb);;모든 파일 (*)"
        ))
        ml.addWidget(self._cdl_model_edit); ml.addWidget(btn)

        self._cdl_conf = QDoubleSpinBox()
        self._cdl_conf.setRange(0.0, 1.0); self._cdl_conf.setSingleStep(0.05)
        self._cdl_conf.setValue(0.5)
        self._cdl_conf.setToolTip("이 값 이상인 결과만 OK 후보로 처리")

        self._cdl_stream = QLineEdit()
        self._cdl_stream.setPlaceholderText("Stream1")
        self._cdl_stream.setToolTip("ViDi 스트림 이름 (기본값: Stream1)")

        self._cdl_tool = QLineEdit()
        self._cdl_tool.setPlaceholderText("(비우면 전체 실행)")
        self._cdl_tool.setToolTip("특정 ViDi 툴 이름만 실행 (비우면 스트림 전체)")

        self._cdl_ok_cls = QLineEdit()
        self._cdl_ok_cls.setPlaceholderText("OK, PASS  (쉼표 구분, 비우면 모두 OK)")
        self._cdl_ok_cls.setToolTip("OK 판정으로 인정할 클래스 이름 목록")

        hint = QLabel(
            "📌 Windows 전용 — Cognex VisionPro Deep Learning (vidi2.dll) 필요\n"
            "런타임 데이터베이스는 ViDi Suite 에서 내보낸 .vidb 파일입니다."
        )
        hint.setStyleSheet("font-size:11px; color:#666;")
        hint.setWordWrap(True)

        mw = QWidget(); mw.setLayout(ml)
        f.addRow("런타임 DB:", mw)
        f.addRow("임계값:",   self._cdl_conf)
        f.addRow("스트림:",   self._cdl_stream)
        f.addRow("툴 이름:",  self._cdl_tool)
        f.addRow("OK 클래스:", self._cdl_ok_cls)
        f.addRow("", hint)
        return w

    def _build_ocr_params(self) -> QWidget:
        """OCR 문자 인식 파라미터"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 12, 10, 12); f.setSpacing(8)

        self._ocr_engine_cmb = QComboBox()
        self._ocr_engine_cmb.addItem("EasyOCR  (권장·빠름, 오프라인 캐시)", "easyocr")
        self._ocr_engine_cmb.addItem("PaddleOCR  (경량, CPU 가능)", "paddleocr")
        self._ocr_engine_cmb.addItem("Qwen3-VL  (최고 정확도, GPU 권장)", "qwen3vl")

        self._ocr_lang_edit = QLineEdit()
        self._ocr_lang_edit.setPlaceholderText("en")
        self._ocr_lang_edit.setToolTip("PaddleOCR/EasyOCR 언어 코드 (영문+숫자: en, 한국어: korean)")

        # ROI
        self._ocr_roi_x = QSpinBox(); self._ocr_roi_x.setRange(0, 16384)
        self._ocr_roi_y = QSpinBox(); self._ocr_roi_y.setRange(0, 16384)
        self._ocr_roi_w = QSpinBox(); self._ocr_roi_w.setRange(0, 16384)
        self._ocr_roi_h = QSpinBox(); self._ocr_roi_h.setRange(0, 16384)
        roi_hint = QLabel("w=0, h=0 이면 전체 이미지")
        roi_hint.setStyleSheet("font-size:11px; color:#777;")
        xy_row = QHBoxLayout()
        xy_row.addWidget(QLabel("X:")); xy_row.addWidget(self._ocr_roi_x)
        xy_row.addWidget(QLabel("Y:")); xy_row.addWidget(self._ocr_roi_y)
        wh_row = QHBoxLayout()
        wh_row.addWidget(QLabel("W:")); wh_row.addWidget(self._ocr_roi_w)
        wh_row.addWidget(QLabel("H:")); wh_row.addWidget(self._ocr_roi_h)

        # Qwen3-VL 전용 — 로컬 모델 경로
        _model_row = QHBoxLayout()
        self._ocr_model_id_edit = QLineEdit()
        self._ocr_model_id_edit.setPlaceholderText("/path/to/Qwen3-VL-8B-Instruct")
        self._ocr_model_id_edit.setToolTip(
            "다운로드한 모델 폴더 경로를 지정하세요.\n"
            "예) /Users/me/models/Qwen3-VL-8B-Instruct\n"
            "다운로드: huggingface-cli download Qwen/Qwen3-VL-8B-Instruct"
        )
        _btn_browse_model = QPushButton("…")
        _btn_browse_model.setFixedWidth(32)
        _btn_browse_model.setToolTip("모델 폴더 선택")
        _btn_browse_model.clicked.connect(self._browse_qwen_model_dir)
        _model_row.addWidget(self._ocr_model_id_edit)
        _model_row.addWidget(_btn_browse_model)
        self._ocr_quantize_chk = QCheckBox("8-bit 양자화 (CUDA VRAM 절약)")

        self._ocr_pattern_edit = QLineEdit()
        self._ocr_pattern_edit.setPlaceholderText("예: ^[A-Z0-9]{4}$  (비우면 전체 허용)")
        self._ocr_pattern_edit.setToolTip(
            "정규식 패턴 — 매칭되는 텍스트만 결과로 반환\n"
            "예) ^[A-Z0-9]{4}$  →  4자리 영대문자+숫자만\n"
            "    ^[A-Z]{1}[0-9]{3}$  →  영문1+숫자3"
        )

        f.addRow("OCR 엔진:", self._ocr_engine_cmb)
        f.addRow("언어:", self._ocr_lang_edit)
        f.addRow("텍스트 패턴:", self._ocr_pattern_edit)
        f.addRow("ROI 위치:", xy_row)
        f.addRow("ROI 크기:", wh_row)
        f.addRow(roi_hint)
        self._ocr_model_lbl = QLabel("모델 경로:")
        f.addRow(self._ocr_model_lbl, _model_row)
        self._ocr_quantize_lbl = QLabel("")
        f.addRow(self._ocr_quantize_lbl, self._ocr_quantize_chk)

        def _toggle_qwen(idx: int):
            is_qwen = self._ocr_engine_cmb.currentData() == "qwen3vl"
            self._ocr_model_id_edit.setVisible(is_qwen)
            self._ocr_model_lbl.setVisible(is_qwen)
            self._ocr_quantize_chk.setVisible(is_qwen)
            self._ocr_quantize_lbl.setVisible(is_qwen)
            self._ocr_lang_edit.setEnabled(not is_qwen)

        self._ocr_engine_cmb.currentIndexChanged.connect(_toggle_qwen)
        _toggle_qwen(0)
        return w

    def _build_none_params(self) -> QWidget:
        """미사용 — 안내 텍스트만 표시"""
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(w); lay.setContentsMargins(10, 12, 10, 12)
        lbl = QLabel("이 툴에서는 검사를 수행하지 않습니다.")
        lbl.setStyleSheet("color:#555; font-size:12px;")
        lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(lbl)
        return w

    def _browse_model_to(self, target: QLineEdit,
                         filt: str = "모델 파일 (*.onnx *.pt);;ONNX (*.onnx);;PyTorch (*.pt)"):
        path, _ = QFileDialog.getOpenFileName(self, "파일 선택", "", filt)
        if path:
            target.setText(path)

    def _on_engine_changed(self, idx: int):
        """엔진 변경 시 수동검사 뷰 드로잉 모드 업데이트"""
        cam_idx = self._insp_cam_combo.currentIndex()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        row = self._tool_list.currentRow()
        existing = None
        if 0 <= row < len(cam_tools):
            roi = getattr(cam_tools[row], "roi", [])
            existing = list(roi) if len(roi) == 4 else None
        engine = self._tool_engine.currentData()
        if engine == "caliper":
            self._mi_view.set_mode("line", existing)
        elif engine in ("pattern", "blob", "cognex_dl", "ocr"):
            self._mi_view.set_mode("rect", existing)
        else:
            self._mi_view.set_mode("none")

    # ── 수동 검사 패널 ────────────────────────────
    def _build_manual_panel(self) -> QWidget:
        self._mi_img_paths: list = []   # Path objects

        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(4)

        # ── 헤더 ──────────────────────────────────
        hdr = QLabel("수동 검사")
        hdr.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        root.addWidget(hdr)

        # ── 본문 스플리터: 좌=컨트롤 / 우=뷰+결과 ──
        body = QSplitter(Qt.Horizontal)

        # ─────────────────────────────────────────
        # 왼쪽: 컨트롤 상단 + 가로 파일 목록 하단
        # ─────────────────────────────────────────
        left = QWidget()
        left.setMinimumWidth(170)
        left.setMaximumWidth(270)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(6)

        # 파일/폴더 불러오기
        load_row = QHBoxLayout()
        btn_file = QPushButton("파일")
        btn_file.setFixedHeight(28)
        btn_file.clicked.connect(self._manual_browse_image)
        btn_folder = QPushButton("폴더")
        btn_folder.setFixedHeight(28)
        btn_folder.clicked.connect(self._manual_browse_folder)
        btn_del_mi = QPushButton("삭제")
        btn_del_mi.setFixedHeight(28)
        btn_del_mi.setStyleSheet("color:#f85149;")
        btn_del_mi.clicked.connect(self._manual_del_selected)
        load_row.addWidget(btn_file)
        load_row.addWidget(btn_folder)
        load_row.addWidget(btn_del_mi)
        ll.addLayout(load_row)

        # 이전/다음 + 카운터
        nav_row = QHBoxLayout()
        btn_prev = QPushButton("◀")
        btn_prev.setFixedWidth(34)
        btn_prev.clicked.connect(self._manual_prev)
        self._mi_counter = QLabel("0 / 0")
        self._mi_counter.setAlignment(Qt.AlignCenter)
        self._mi_counter.setStyleSheet("font-size:12px; color:#888;")
        btn_next = QPushButton("▶")
        btn_next.setFixedWidth(34)
        btn_next.clicked.connect(self._manual_next)
        nav_row.addWidget(btn_prev)
        nav_row.addWidget(self._mi_counter, stretch=1)
        nav_row.addWidget(btn_next)
        ll.addLayout(nav_row)

        # 자동 검사 체크박스
        self._mi_auto_check = QCheckBox("이동 시 자동 검사")
        self._mi_auto_check.setStyleSheet("font-size:12px; color:#aaa9fc;")
        ll.addWidget(self._mi_auto_check)

        # 검사 실행 버튼
        self._mi_run = QPushButton("▶  검사 실행")
        self._mi_run.setStyleSheet(
            "background:#2a5298; color:white; font-weight:bold; padding:6px;"
        )
        self._mi_run.clicked.connect(self._manual_run)
        ll.addWidget(self._mi_run)

        ll.addStretch()

        # ── 가로 파일 목록 (하단) ──────────────────
        _list_hdr = QLabel("파일 목록")
        _list_hdr.setStyleSheet("font-size:11px; color:#666; margin-top:4px;")
        ll.addWidget(_list_hdr)

        self._mi_img_list = QListWidget()
        self._mi_img_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        # 가로 흐름 (파일명 배지처럼 나열)
        self._mi_img_list.setFlow(QListView.Flow.LeftToRight)
        self._mi_img_list.setWrapping(True)          # 넘치면 다음 줄로
        self._mi_img_list.setResizeMode(QListView.ResizeMode.Adjust)
        self._mi_img_list.setSpacing(2)
        self._mi_img_list.setUniformItemSizes(True)
        self._mi_img_list.setMinimumHeight(80)
        self._mi_img_list.setMaximumHeight(160)
        self._mi_img_list.setStyleSheet(
            "QListWidget{font-size:11px; background:#0d1117; border:1px solid #2a2a3a;}"
            "QListWidget::item{padding:3px 8px; border-radius:3px;}"
            "QListWidget::item:selected{background:#2a3a6a; color:#aaa9fc;}"
            "QListWidget::item:hover{background:#1e2a3a;}"
        )
        self._mi_img_list.currentRowChanged.connect(self._manual_on_list_changed)
        ll.addWidget(self._mi_img_list)

        body.addWidget(left)

        # ─────────────────────────────────────────
        # 오른쪽: 뷰 (크게) + 하단 결과 패널
        # ─────────────────────────────────────────
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.setSpacing(4)

        # 인터랙티브 뷰 — 툴바 람다가 참조하므로 먼저 생성
        self._mi_view = _InteractiveView()
        self._mi_view.setMinimumHeight(300)
        self._mi_view.shape_done.connect(self._on_shape_drawn)

        # 뷰 툴바
        _tb = QHBoxLayout()
        _tb.setSpacing(4)
        _btn_fit = QPushButton("⊡ 맞춤")
        _btn_fit.setFixedHeight(24)
        _btn_fit.setToolTip("이미지를 화면에 맞게 조정 (더블클릭과 동일)")
        _btn_fit.setStyleSheet("font-size:11px; padding:2px 6px;")
        _btn_fit.clicked.connect(self._mi_view.fit)
        _btn_zoom_in = QPushButton("+")
        _btn_zoom_in.setFixedSize(24, 24)
        _btn_zoom_in.setStyleSheet("font-size:13px; font-weight:bold;")
        _btn_zoom_in.clicked.connect(
            lambda: self._mi_view._apply_zoom(1.3, QPoint(self._mi_view.width() // 2,
                                                           self._mi_view.height() // 2))
        )
        _btn_zoom_out = QPushButton("−")
        _btn_zoom_out.setFixedSize(24, 24)
        _btn_zoom_out.setStyleSheet("font-size:13px; font-weight:bold;")
        _btn_zoom_out.clicked.connect(
            lambda: self._mi_view._apply_zoom(1 / 1.3, QPoint(self._mi_view.width() // 2,
                                                                self._mi_view.height() // 2))
        )
        _tb.addWidget(_btn_fit)
        _tb.addWidget(_btn_zoom_out)
        _tb.addWidget(_btn_zoom_in)
        _tb.addStretch()
        _hint = QLabel("더블클릭: 리셋  |  우클릭 드래그: 패닝")
        _hint.setStyleSheet("font-size:10px; color:#555;")
        _tb.addWidget(_hint)
        rl.addLayout(_tb)
        rl.addWidget(self._mi_view, stretch=1)

        # ── 하단 결과 패널: 판정 | 구분 | 검출 테이블 ──
        bottom = QFrame()
        bottom.setFrameShape(QFrame.StyledPanel)
        bottom.setStyleSheet(
            "QFrame{background:#0d1117; border:1px solid #2a2a3a; border-radius:4px;}"
        )
        bottom.setFixedHeight(116)
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(12, 6, 12, 6)
        bl.setSpacing(14)

        # 판정 섹션
        verdict_col = QVBoxLayout()
        verdict_col.setSpacing(2)
        _v_hdr = QLabel("판  정")
        _v_hdr.setStyleSheet(
            "font-size:10px; color:#555; font-weight:600; letter-spacing:2px;"
        )
        _v_hdr.setAlignment(Qt.AlignCenter)
        verdict_col.addWidget(_v_hdr)
        self._mi_verdict = QLabel("—")
        self._mi_verdict.setAlignment(Qt.AlignCenter)
        self._mi_verdict.setFixedWidth(110)
        self._mi_verdict.setStyleSheet(
            "font-size:24px; font-weight:800; padding:6px; border-radius:4px; color:#555;"
        )
        verdict_col.addWidget(self._mi_verdict, stretch=1)
        bl.addLayout(verdict_col)

        _sep = QFrame()
        _sep.setFrameShape(QFrame.VLine)
        _sep.setStyleSheet("QFrame{color:#2a2a3a; background:#2a2a3a;}")
        bl.addWidget(_sep)

        # 검출 결과 테이블 섹션
        result_col = QVBoxLayout()
        result_col.setSpacing(2)
        _r_hdr = QLabel("검출 결과")
        _r_hdr.setStyleSheet(
            "font-size:10px; color:#555; font-weight:600; letter-spacing:1px;"
        )
        result_col.addWidget(_r_hdr)
        self._mi_det_table = QTableWidget()
        self._mi_det_table.setColumnCount(3)
        self._mi_det_table.setHorizontalHeaderLabels(["클래스", "신뢰도", "위치(px)"])
        self._mi_det_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._mi_det_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self._mi_det_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeToContents
        )
        self._mi_det_table.verticalHeader().setVisible(False)
        self._mi_det_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._mi_det_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._mi_det_table.setStyleSheet(
            "QTableWidget{font-size:12px; background:#0d1117; border:none;"
            " gridline-color:#1e2630;}"
            "QHeaderView::section{background:#161b22; color:#888; font-size:11px;"
            " padding:2px; border:none; border-right:1px solid #1e2630;}"
        )
        result_col.addWidget(self._mi_det_table)
        bl.addLayout(result_col, stretch=1)

        rl.addWidget(bottom)

        body.addWidget(right)
        body.setSizes([220, 600])
        root.addWidget(body, stretch=1)

        return w


    def _browse_tool_model(self):
        """YOLO 툴 폼의 모델 파일 찾기 (레거시 호환)"""
        self._browse_model_to(self._yolo_model_edit)

    def _browse_qwen_model_dir(self):
        """Qwen3-VL 로컬 모델 폴더 선택"""
        cur = self._ocr_model_id_edit.text().strip() or self._last_browse_dir
        folder = QFileDialog.getExistingDirectory(self, "Qwen 모델 폴더 선택", cur)
        if folder:
            self._ocr_model_id_edit.setText(folder)
            self._last_browse_dir = folder

    def _manual_browse_image(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "이미지 선택", self._last_browse_dir,
            "이미지 (*.jpg *.jpeg *.png *.bmp *.tiff *.tif)"
        )
        if paths:
            self._last_browse_dir = str(Path(paths[0]).parent)
            self._manual_load_paths(paths)

    def _manual_browse_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "폴더 선택", self._last_browse_dir
        )
        if not folder:
            return
        self._last_browse_dir = folder
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        paths = sorted(
            str(p) for p in Path(folder).iterdir()
            if p.suffix.lower() in exts
        )
        self._manual_load_paths(paths)

    def _manual_del_selected(self):
        rows = sorted(
            {idx.row() for idx in self._mi_img_list.selectedIndexes()},
            reverse=True,
        )
        for row in rows:
            if 0 <= row < len(self._mi_img_paths):
                self._mi_img_paths.pop(row)
                self._mi_img_list.takeItem(row)
        self._manual_update_counter()
        if self._mi_img_paths:
            new_row = min(rows[-1] if rows else 0, len(self._mi_img_paths) - 1)
            self._mi_img_list.setCurrentRow(new_row)

    def _manual_load_paths(self, paths: list):
        self._mi_img_paths = [Path(p) for p in paths]
        self._mi_img_list.blockSignals(True)
        self._mi_img_list.clear()
        for p in self._mi_img_paths:
            self._mi_img_list.addItem(p.name)
        self._mi_img_list.blockSignals(False)
        self._manual_update_counter()
        if self._mi_img_paths:
            self._mi_img_list.setCurrentRow(0)
            self._manual_on_list_changed(0)

    def _manual_on_list_changed(self, row: int):
        if not (0 <= row < len(self._mi_img_paths)):
            return
        path = str(self._mi_img_paths[row])
        self._mi_view.set_path(path)
        self._manual_update_counter()
        self._mi_verdict.setText("—")
        self._mi_verdict.setStyleSheet(
            "font-size:22px; font-weight:800; padding:4px; border-radius:4px; color:#555;"
        )
        self._mi_det_table.setRowCount(0)
        if self._mi_auto_check.isChecked():
            self._manual_run()

    def _manual_prev(self):
        row = self._mi_img_list.currentRow()
        if row > 0:
            self._mi_img_list.setCurrentRow(row - 1)

    def _manual_next(self):
        row = self._mi_img_list.currentRow()
        if row < self._mi_img_list.count() - 1:
            self._mi_img_list.setCurrentRow(row + 1)

    def _manual_update_counter(self):
        total = self._mi_img_list.count()
        cur   = self._mi_img_list.currentRow() + 1 if total else 0
        self._mi_counter.setText(f"{cur} / {total}")

    def _manual_run(self):
        row = self._mi_img_list.currentRow()
        if not (0 <= row < len(self._mi_img_paths)):
            QMessageBox.warning(self, "입력 오류", "이미지를 선택하세요.")
            return
        img_path = str(self._mi_img_paths[row])
        if self._infer_thread and self._infer_thread.isRunning():
            return

        # 현재 선택된 툴의 설정 읽기
        cam_idx   = self._insp_cam_combo.currentIndex()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        tool_row  = self._tool_list.currentRow()
        tool = cam_tools[tool_row] if 0 <= tool_row < len(cam_tools) else None

        if not tool:
            QMessageBox.warning(self, "입력 오류", "툴을 선택하세요.")
            return

        engine = getattr(tool, "engine", "yolo")

        # YOLO만 model_path 필수
        if engine == "yolo":
            model_path = getattr(tool, "model_path", "")
            if not model_path:
                QMessageBox.warning(self, "입력 오류",
                                    "툴에 모델 파일이 지정되어 있지 않습니다.\n"
                                    "검사 설정 > 툴 폼에서 모델 파일을 설정하세요.")
                return

        self._mi_run.setEnabled(False)
        self._mi_verdict.setText("추론 중…")
        self._mi_verdict.setStyleSheet(
            "font-size:16px; font-weight:700; padding:4px; border-radius:4px; color:#888;"
        )
        self._mi_infer_row = row

        cam_px_mm = 1.0
        if 0 <= cam_idx < len(self.recipe.cameras):
            cam_px_mm = self.recipe.cameras[cam_idx].px_per_mm or 1.0

        if engine == "yolo":
            worker = _InferWorker(
                model_path=tool.model_path,
                img_path=img_path,
                conf=tool.confidence_threshold,
                iou=tool.iou_threshold,
                device=tool.device,
                ok_classes=tool.ok_classes,
            )
            thread = QThread(self)
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.done.connect(self._manual_on_result)
            worker.error.connect(self._manual_on_error)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._manual_on_thread_done)
            self._infer_worker = worker
            self._infer_thread = thread
            thread.start()
        else:
            # OCR / barcode / blob 등 — 백그라운드 스레드에서 실행
            # 캐시 키: 툴 설정이 같으면 기존 로드된 엔진 재사용
            _cache_key = f"{engine}|{sorted(tool.ok_classes)}"
            _cached = self._cached_engine if self._cached_engine_key == _cache_key else None
            if _cached is None and self._cached_engine is not None:
                # 설정이 바뀌었으면 이전 엔진 언로드
                try:
                    self._cached_engine.unload()
                except Exception:
                    pass
                self._cached_engine = None
                self._cached_engine_key = ""

            worker = _AdapterWorker(
                tool=tool, img_path=img_path, px_per_mm=cam_px_mm,
                loaded_engine=_cached,
            )
            thread = QThread(self)
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.done.connect(self._manual_on_result)
            worker.error.connect(self._manual_on_error)
            worker.finished.connect(thread.quit)
            # 워커가 끝난 뒤 로드된 엔진을 캐시에 저장
            worker.finished.connect(
                lambda: self._save_engine_cache(worker, _cache_key)
            )
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._manual_on_thread_done)
            self._infer_worker = worker
            self._infer_thread = thread
            thread.start()

    def _save_engine_cache(self, worker, key: str):
        """워커가 로드한 엔진을 캐시에 보관."""
        eng = getattr(worker, "loaded_engine", None)
        if eng is not None:
            self._cached_engine = eng
            self._cached_engine_key = key

    def closeEvent(self, e):
        """페이지 닫힐 때 캐시된 엔진 언로드."""
        if self._cached_engine is not None:
            try:
                self._cached_engine.unload()
            except Exception:
                pass
            self._cached_engine = None
        super().closeEvent(e)

    def _manual_on_error(self, msg: str):
        QMessageBox.critical(self, "추론 오류", msg)
        self._mi_run.setEnabled(True)

    def _manual_on_thread_done(self):
        self._mi_run.setEnabled(True)
        self._infer_worker = None
        self._infer_thread = None

    def _manual_on_result(self, overlay_np, detections, verdict):
        self._mi_view.set_cv2(overlay_np)

        is_ok = verdict == "OK"
        is_ng = verdict.startswith("NG")
        if is_ok:
            style = ("font-size:22px; font-weight:800; padding:4px; border-radius:4px;"
                     "color:#00cc66; border:2px solid #00cc66;")
        elif is_ng:
            style = ("font-size:22px; font-weight:800; padding:4px; border-radius:4px;"
                     "color:#ff4444; border:2px solid #ff4444;")
        else:
            style = "font-size:22px; font-weight:800; padding:4px; border-radius:4px; color:#888;"

        # 판정 레이블: OK/NG 만 크게, 상세 텍스트는 리턴값 섹션으로
        verdict_short = "OK" if is_ok else ("NG" if is_ng else verdict)
        self._mi_verdict.setText(verdict_short)
        self._mi_verdict.setStyleSheet(style)

        # 리턴값 테이블 채우기
        t = self._mi_det_table
        t.setRowCount(len(detections))
        for row, det in enumerate(detections):
            cls_name, conf = det[0], det[1]
            bbox = det[2:] if len(det) > 2 else []
            t.setItem(row, 0, QTableWidgetItem(str(cls_name)))
            t.setItem(row, 1, QTableWidgetItem(f"{conf:.3f}"))
            if bbox and any(v != 0 for v in bbox):
                x1, y1, x2, y2 = bbox[:4]
                t.setItem(row, 2, QTableWidgetItem(f"{x1},{y1} – {x2},{y2}"))
            else:
                t.setItem(row, 2, QTableWidgetItem("—"))
        if not detections:
            t.setRowCount(1)
            empty = QTableWidgetItem("(결과 없음)")
            empty.setForeground(__import__("PySide6.QtGui", fromlist=["QColor"]).QColor("#555"))
            t.setItem(0, 0, empty)
            t.setItem(0, 1, QTableWidgetItem(""))
            t.setItem(0, 2, QTableWidgetItem(""))

        # 목록 아이템에 결과 표시
        row = getattr(self, "_mi_infer_row", self._mi_img_list.currentRow())
        if 0 <= row < len(self._mi_img_paths):
            icon  = "✓" if is_ok else ("✗" if is_ng else "·")
            color = "#00cc66" if is_ok else ("#ff4444" if is_ng else "#888")
            item  = self._mi_img_list.item(row)
            if item:
                item.setText(f"{icon} {self._mi_img_paths[row].name}")
                from PySide6.QtGui import QColor
                item.setForeground(QColor(color))

    # ── 카메라 콤보 헬퍼 ─────────────────────────
    def _refresh_cam_list(self):
        from app.camera.manager import CameraRepository
        hw_cams = CameraRepository.instance().all
        ocr_idx = self.recipe.ocr.camera_index
        items = [
            f"CAM {hw.index}  {hw.label}" + ("  [OCR]" if hw.index == ocr_idx else "")
            for hw in hw_cams
        ]
        for combo in (self._cam_combo, self._insp_cam_combo):
            combo.blockSignals(True)
            combo.clear()
            for txt in items:
                combo.addItem(txt)
            combo.blockSignals(False)
        if hw_cams:
            self._cam_combo.setCurrentIndex(0)
            self._on_cam_changed(0)
            self._insp_cam_combo.setCurrentIndex(0)
            self._on_insp_cam_changed(0)

    def _on_cam_changed(self, idx: int):
        from app.camera.manager import CameraRepository
        hw_cams = CameraRepository.instance().all
        if not (0 <= idx < len(hw_cams)):
            return
        hw = hw_cams[idx]
        # recipe.cameras may be shorter than hw_cams; fall back to defaults
        c = self.recipe.cameras[idx] if idx < len(self.recipe.cameras) else None
        self._cam_label.setText(hw.label)
        self._cam_serial.setText(hw.serial)
        self._cam_exposure.setValue(hw.exposure_us)
        self._cam_gain.setValue(hw.gain_db)
        self._cam_width.setValue(hw.width)
        self._cam_height.setValue(hw.height)
        self._cam_offset_x.setValue(hw.offset_x)
        self._cam_offset_y.setValue(hw.offset_y)
        tidx = self._cam_trigger.findText(hw.trigger_mode)
        if tidx >= 0:
            self._cam_trigger.setCurrentIndex(tidx)
        # flags come from recipe.cameras (VT-specific)
        self._cam_enabled.setChecked(c.enabled if c else True)
        self._cam_use_measurement.setChecked(c.use_measurement if c else False)
        self._cam_use_ocr.setChecked(c.use_ocr if c else False)
        self._cam_ocr_target.setChecked(self.recipe.ocr.camera_index == idx)
        # 캘리브레이션 필드 (하드웨어)
        self._cam_focal.setValue(hw.focal_length_mm)
        self._cam_sensor_w.setValue(hw.sensor_width_mm)
        self._cam_wd.setValue(hw.working_distance_mm)
        self._cam_px_per_mm.setValue(hw.px_per_mm)
        # 더미 이미지 경로
        self._cam_dummy_path.setText(hw.dummy_image_path)

    def _on_insp_cam_changed(self, idx: int):
        self._refresh_tool_list(cam_idx=idx)

    def _cam_apply(self):
        from app.camera.manager import CameraRepository, CameraHardware
        cam_repo = CameraRepository.instance()
        hw_cams = cam_repo.all
        idx = self._cam_combo.currentIndex()
        if not (0 <= idx < len(hw_cams)):
            return
        hw = hw_cams[idx]
        # 하드웨어 필드 → CameraRepository 저장
        updated_hw = CameraHardware(
            index=hw.index,
            label=self._cam_label.text().strip() or f"CAM{idx}",
            serial=self._cam_serial.text().strip(),
            exposure_us=self._cam_exposure.value(),
            gain_db=self._cam_gain.value(),
            width=self._cam_width.value(),
            height=self._cam_height.value(),
            offset_x=self._cam_offset_x.value(),
            offset_y=self._cam_offset_y.value(),
            trigger_mode=self._cam_trigger.currentText(),
            focal_length_mm=self._cam_focal.value(),
            sensor_width_mm=self._cam_sensor_w.value(),
            working_distance_mm=self._cam_wd.value(),
            px_per_mm=self._cam_px_per_mm.value(),
            dummy_image_path=self._cam_dummy_path.text().strip(),
        )
        cam_repo.update(updated_hw)
        # 플래그 필드 → recipe.cameras (VT별)
        if idx < len(self.recipe.cameras):
            c = self.recipe.cameras[idx]
            c.label           = updated_hw.label
            c.serial          = updated_hw.serial
            c.enabled         = self._cam_enabled.isChecked()
            c.use_inference   = True   # 툴이 있으면 자동 활성
            c.use_measurement = self._cam_use_measurement.isChecked()
            c.use_ocr         = self._cam_use_ocr.isChecked()
            c.focal_length_mm    = updated_hw.focal_length_mm
            c.sensor_width_mm    = updated_hw.sensor_width_mm
            c.working_distance_mm = updated_hw.working_distance_mm
            c.px_per_mm          = updated_hw.px_per_mm
        if self._cam_ocr_target.isChecked():
            self.recipe.ocr.camera_index = idx
        # recipe.px_per_mm 리스트 동기화
        while len(self.recipe.px_per_mm) <= idx:
            self.recipe.px_per_mm.append(1.0)
        self.recipe.px_per_mm[idx] = updated_hw.px_per_mm
        self._refresh_cam_list()
        self._cam_combo.setCurrentIndex(idx)

    def _calib_auto_calc(self):
        """렌즈 스펙으로 px/mm 자동 계산: px_per_mm = width_px × focal_mm / (sensor_w_mm × wd_mm)"""
        focal  = self._cam_focal.value()
        sensor = self._cam_sensor_w.value()
        wd     = self._cam_wd.value()
        width  = self._cam_width.value()
        if focal <= 0 or sensor <= 0 or wd <= 0 or width <= 0:
            QMessageBox.warning(
                self, "계산 오류",
                "초점거리·센서 폭·작업거리·해상도(폭)를 모두 입력하세요."
            )
            return
        px_per_mm = width * focal / (sensor * wd)
        self._cam_px_per_mm.setValue(px_per_mm)

    def _calib_manual(self):
        """참조물 이미지로 px/mm 수동 캘리브레이션"""
        from app.ui.dialogs.calibration_dialog import CalibrationDialog
        dlg = CalibrationDialog(self)
        if dlg.exec():
            self._cam_px_per_mm.setValue(dlg.result_px_per_mm)

    def _browse_dummy_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "더미 이미지 선택",
            self._cam_dummy_path.text() or "",
            "이미지 파일 (*.png *.jpg *.jpeg *.bmp *.tiff *.tif);;모든 파일 (*)",
        )
        if path:
            self._cam_dummy_path.setText(path)

    def _cam_add(self):
        from app.camera.manager import CameraRepository
        from app.core.recipe import CameraConfig
        cam_repo = CameraRepository.instance()
        new_hw = cam_repo.add()
        i = len(self.recipe.cameras)
        self.recipe.cameras.append(CameraConfig(
            label=new_hw.label,
            serial=new_hw.serial,
        ))
        self._refresh_cam_list()
        self._cam_combo.setCurrentIndex(i)

    def _cam_del(self):
        from app.camera.manager import CameraRepository
        cam_repo = CameraRepository.instance()
        hw_cams = cam_repo.all
        idx = self._cam_combo.currentIndex()
        if 0 <= idx < len(hw_cams):
            cam_repo.remove(hw_cams[idx].index)
            if idx < len(self.recipe.cameras):
                self.recipe.cameras.pop(idx)
            self._refresh_cam_list()

    # ── 툴 목록 헬퍼 ─────────────────────────────
    def _refresh_tool_list(self, cam_idx: int = -1):
        if cam_idx < 0:
            cam_idx = self._insp_cam_combo.currentIndex()
        self._tool_list.blockSignals(True)
        self._tool_list.clear()
        for t in self.recipe.tools:
            if t.camera_index == cam_idx:
                self._tool_list.addItem(t.name or t.id)
        self._tool_list.blockSignals(False)
        if self._tool_list.count():
            self._tool_list.setCurrentRow(0)
            self._on_tool_row_changed(0)

    def _on_tool_row_changed(self, row: int):
        cam_idx = self._insp_cam_combo.currentIndex()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        if not (0 <= row < len(cam_tools)):
            return
        t = cam_tools[row]

        # 고정 헤더
        self._tool_id_edit.setText(t.id)
        self._tool_name_edit.setText(t.name)
        engine_idx = self._tool_engine.findData(t.engine)
        # blockSignals 으로 스택 이중 전환 방지
        self._tool_engine.blockSignals(True)
        self._tool_engine.setCurrentIndex(max(0, engine_idx))
        self._tool_engine.blockSignals(False)
        self._engine_params_stack.setCurrentIndex(max(0, engine_idx))

        # 공통 하단
        self._tool_spec_key.setText(t.spec_key)

        # ROI 문자열 헬퍼
        roi = getattr(t, "roi", [])
        roi_txt = f"[{roi[0]}, {roi[1]}, {roi[2]}, {roi[3]}]" if len(roi) == 4 else "미설정"
        existing = list(roi) if len(roi) == 4 else None

        # ok_classes → key=value dict (caliper/blob용)
        kv = self._parse_kv(t.ok_classes)

        if t.engine == "yolo":
            self._yolo_model_edit.setText(getattr(t, "model_path", ""))
            self._yolo_conf.setValue(t.confidence_threshold)
            self._yolo_iou.setValue(t.iou_threshold)
            self._yolo_device.setCurrentText(t.device)
            self._yolo_ok_cls.setText(", ".join(t.ok_classes))
            self._mi_view.set_mode("none")

        elif t.engine == "barcode":
            self._bc_patterns.setText(", ".join(t.ok_classes))
            self._mi_view.set_mode("none")

        elif t.engine == "caliper":
            self._cal_roi_lbl.setText(roi_txt)
            self._cal_thr1.setValue(int(kv.get("threshold1", 50)))
            self._cal_thr2.setValue(int(kv.get("threshold2", 150)))
            self._cal_nominal.setValue(float(kv.get("nominal", 0.0)))
            self._cal_upper.setValue(float(kv.get("upper", 0.5)))
            self._cal_lower.setValue(float(kv.get("lower", 0.5)))
            self._cal_subpixel.setChecked(kv.get("subpixel", "1") != "0")
            self._mi_view.set_mode("line", existing)

        elif t.engine == "pattern":
            self._pat_template_edit.setText(getattr(t, "model_path", ""))
            self._pat_conf.setValue(t.confidence_threshold)
            self._pat_roi_lbl.setText(roi_txt)
            self._mi_view.set_mode("rect", existing)

        elif t.engine == "blob":
            self._blob_lo.setValue(int(kv.get("lo", 0)))
            self._blob_hi.setValue(int(kv.get("hi", 255)))
            self._blob_min.setValue(int(kv.get("min", 0)))
            self._blob_max.setValue(int(kv.get("max", 1_000_000)))
            self._blob_roi_lbl.setText(roi_txt)
            self._mi_view.set_mode("rect", existing)

        elif t.engine == "cognex_dl":
            self._cdl_model_edit.setText(getattr(t, "model_path", ""))
            self._cdl_conf.setValue(t.confidence_threshold)
            # ok_classes 에서 stream/tool 설정값과 OK 클래스 분리
            kv2 = {}
            ok_cls_list = []
            for item in t.ok_classes:
                if "=" in item:
                    k2, _, v2 = item.partition("=")
                    kv2[k2.strip().lower()] = v2.strip()
                elif item.strip():
                    ok_cls_list.append(item.strip())
            self._cdl_stream.setText(kv2.get("stream", ""))
            self._cdl_tool.setText(kv2.get("tool", ""))
            self._cdl_ok_cls.setText(", ".join(ok_cls_list))
            self._mi_view.set_mode("rect", existing)

        elif t.engine == "ocr":
            kv_ocr = self._parse_kv(t.ok_classes)
            eng_idx = self._ocr_engine_cmb.findData(kv_ocr.get("engine", "easyocr"))
            self._ocr_engine_cmb.setCurrentIndex(max(0, eng_idx))
            self._ocr_lang_edit.setText(kv_ocr.get("lang", "korean"))
            self._ocr_pattern_edit.setText(kv_ocr.get("pattern", ""))
            self._ocr_roi_x.setValue(int(kv_ocr.get("roi_x", 0)))
            self._ocr_roi_y.setValue(int(kv_ocr.get("roi_y", 0)))
            self._ocr_roi_w.setValue(int(kv_ocr.get("roi_w", 0)))
            self._ocr_roi_h.setValue(int(kv_ocr.get("roi_h", 0)))
            self._ocr_model_id_edit.setText(kv_ocr.get("model_id", ""))
            self._ocr_quantize_chk.setChecked(kv_ocr.get("quantize", "0") == "1")
            self._mi_view.set_mode("rect", existing)

        else:
            self._mi_view.set_mode("none")

    def _tool_add(self):
        from app.core.recipe import InspectionTool
        cam_idx = self._insp_cam_combo.currentIndex()
        n = len(self.recipe.tools) + 1
        self.recipe.tools.append(
            InspectionTool(id=f"T{n}", name=f"툴{n}", camera_index=cam_idx)
        )
        self._refresh_tool_list(cam_idx=cam_idx)
        self._tool_list.setCurrentRow(self._tool_list.count() - 1)

    def _tool_del(self):
        cam_idx = self._insp_cam_combo.currentIndex()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        rows = sorted(
            {idx.row() for idx in self._tool_list.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            rows = [self._tool_list.currentRow()]
        for row in rows:
            if 0 <= row < len(cam_tools):
                self.recipe.tools.remove(cam_tools[row])
                cam_tools.pop(row)
        self._refresh_tool_list(cam_idx=cam_idx)

    def _tool_apply(self):
        cam_idx = self._insp_cam_combo.currentIndex()
        row = self._tool_list.currentRow()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        if not (0 <= row < len(cam_tools)):
            return
        t = cam_tools[row]
        t.id      = self._tool_id_edit.text().strip() or t.id
        t.name    = self._tool_name_edit.text().strip()
        t.engine  = self._tool_engine.currentData() or "yolo"
        t.spec_key = self._tool_spec_key.text().strip()

        # 엔진별 파라미터 수집
        if t.engine == "yolo":
            t.model_path           = self._yolo_model_edit.text().strip()
            t.confidence_threshold = self._yolo_conf.value()
            t.iou_threshold        = self._yolo_iou.value()
            t.device               = self._yolo_device.currentText()
            t.ok_classes           = [c.strip() for c in
                                       self._yolo_ok_cls.text().split(",") if c.strip()]

        elif t.engine == "barcode":
            t.ok_classes = [c.strip() for c in
                            self._bc_patterns.text().split(",") if c.strip()]

        elif t.engine == "caliper":
            t.ok_classes = [
                f"threshold1={self._cal_thr1.value()}",
                f"threshold2={self._cal_thr2.value()}",
                f"nominal={self._cal_nominal.value()}",
                f"upper={self._cal_upper.value()}",
                f"lower={self._cal_lower.value()}",
                f"subpixel={'1' if self._cal_subpixel.isChecked() else '0'}",
            ]

        elif t.engine == "pattern":
            t.model_path           = self._pat_template_edit.text().strip()
            t.confidence_threshold = self._pat_conf.value()

        elif t.engine == "blob":
            t.ok_classes = [
                f"lo={self._blob_lo.value()}",
                f"hi={self._blob_hi.value()}",
                f"min={self._blob_min.value()}",
                f"max={self._blob_max.value()}",
            ]

        elif t.engine == "cognex_dl":
            t.model_path           = self._cdl_model_edit.text().strip()
            t.confidence_threshold = self._cdl_conf.value()
            stream_val = self._cdl_stream.text().strip() or "Stream1"
            tool_val   = self._cdl_tool.text().strip()
            ok_cls     = [c.strip() for c in
                          self._cdl_ok_cls.text().split(",") if c.strip()]
            t.ok_classes = [f"stream={stream_val}"]
            if tool_val:
                t.ok_classes.append(f"tool={tool_val}")
            t.ok_classes.extend(ok_cls)

        elif t.engine == "ocr":
            engine_val  = self._ocr_engine_cmb.currentData() or "easyocr"
            lang_val    = self._ocr_lang_edit.text().strip() or "korean"
            pattern_val = self._ocr_pattern_edit.text().strip()
            roi_x       = self._ocr_roi_x.value()
            roi_y       = self._ocr_roi_y.value()
            roi_w       = self._ocr_roi_w.value()
            roi_h       = self._ocr_roi_h.value()
            model_id    = self._ocr_model_id_edit.text().strip() or "Qwen/Qwen3-VL-8B-Instruct"
            quantize    = self._ocr_quantize_chk.isChecked()
            t.ok_classes = [
                f"engine={engine_val}",
                f"lang={lang_val}",
                f"pattern={pattern_val}",
                f"roi_x={roi_x}", f"roi_y={roi_y}",
                f"roi_w={roi_w}", f"roi_h={roi_h}",
                f"model_id={model_id}",
                f"quantize={'1' if quantize else '0'}",
            ]
            # recipe.ocr 에도 반영 (파이프라인이 recipe.ocr 을 직접 사용)
            self.recipe.ocr.enabled      = True
            self.recipe.ocr.engine       = engine_val
            self.recipe.ocr.lang         = lang_val
            self.recipe.ocr.pattern      = pattern_val
            self.recipe.ocr.roi          = [roi_x, roi_y, roi_w, roi_h]
            self.recipe.ocr.camera_index = t.camera_index
            self.recipe.ocr.model_id     = model_id
            self.recipe.ocr.quantize     = quantize
            # 해당 카메라의 use_ocr 플래그 활성화
            if t.camera_index < len(self.recipe.cameras):
                self.recipe.cameras[t.camera_index].use_ocr = True

        self._refresh_tool_list(cam_idx=cam_idx)
        self._tool_list.setCurrentRow(row)

    @staticmethod
    def _parse_kv(ok_classes: list) -> dict:
        """["threshold1=50", "nominal=10.5", ...] → {"threshold1": "50", ...}"""
        result = {}
        for item in ok_classes:
            if "=" in item:
                k, _, v = item.partition("=")
                result[k.strip().lower()] = v.strip()
        return result

    def _on_shape_drawn(self, mode: str, coords: list):
        """수동 검사 뷰에서 캘리퍼/패턴/블롭 영역을 드래그로 설정했을 때 호출."""
        cam_idx = self._insp_cam_combo.currentIndex()
        cam_tools = [t for t in self.recipe.tools if t.camera_index == cam_idx]
        row = self._tool_list.currentRow()
        if not (0 <= row < len(cam_tools)):
            return
        t = cam_tools[row]
        t.roi = coords   # [x1,y1,x2,y2]

        roi_txt = f"[{coords[0]}, {coords[1]}, {coords[2]}, {coords[3]}]"
        if t.engine == "caliper":
            self._cal_roi_lbl.setText(roi_txt)
        elif t.engine == "pattern":
            self._pat_roi_lbl.setText(roi_txt)
            self._save_pattern_template(t, coords)
        elif t.engine == "blob":
            self._blob_roi_lbl.setText(roi_txt)
        elif t.engine == "ocr":
            # coords = [x1, y1, x2, y2] → x, y, w, h
            self._ocr_roi_x.setValue(coords[0])
            self._ocr_roi_y.setValue(coords[1])
            self._ocr_roi_w.setValue(coords[2] - coords[0])
            self._ocr_roi_h.setValue(coords[3] - coords[1])

    def _save_pattern_template(self, tool, coords: list):
        """현재 뷰 이미지에서 좌표를 크롭해 템플릿 파일(.png)로 저장."""
        try:
            import cv2
            if not self._mi_view._pix or self._mi_view._pix.isNull():
                return
            # QPixmap → numpy
            img = self._mi_view._pix
            qimg = img.toImage().convertToFormat(QImage.Format_RGB888)
            w, h = qimg.width(), qimg.height()
            ptr = qimg.constBits()
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3)).copy()
            arr = arr[:, :, ::-1]  # RGB → BGR
            x1, y1, x2, y2 = [int(v) for v in coords]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = arr[y1:y2, x1:x2]
            if crop.size == 0:
                return
            # 툴 ID 기반 파일명으로 저장
            from app.core.config import CONFIGS_DIR
            tpl_dir = CONFIGS_DIR / "templates"
            tpl_dir.mkdir(parents=True, exist_ok=True)
            tpl_path = str(tpl_dir / f"{tool.id}_template.png")
            cv2.imwrite(tpl_path, crop)
            tool.model_path = tpl_path
            self._pat_template_edit.setText(tpl_path)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"템플릿 저장 실패: {e}")

    def _build_trigger_panel(self) -> QWidget:
        from app.ui.pages.trigger_page import TriggerPage
        from app.core.trigger_manager import TriggerRepository
        self._trigger_page = TriggerPage()
        self._trigger_page.load_triggers(
            TriggerRepository.instance().all,
            cam_count=len(self.recipe.cameras),
        )
        self._trigger_page.triggers_changed.connect(self._on_triggers_changed)
        return self._trigger_page

    def _on_triggers_changed(self, trigger_dicts: list):
        """TriggerPage 적용 버튼 클릭 → TriggerRepository에 전역 저장."""
        from app.core.trigger_manager import TriggerRepository
        TriggerRepository.instance().save_all(trigger_dicts)

    def _build_judgement_panel(self) -> QWidget:
        w = QWidget()
        layout = QFormLayout(w)
        layout.setContentsMargins(16, 16, 16, 16)
        self._j_vehicle_db = QLineEdit()
        self._j_vehicle_db.setPlaceholderText("vehicle_db/vehicles.json")
        self._j_compare_db = QCheckBox("차량 DB 비교")
        self._j_compare_db.setChecked(True)
        self._j_save_ng = QCheckBox("NG 이미지 저장")
        self._j_save_ng.setChecked(True)
        layout.addRow("차량 DB 경로:", self._j_vehicle_db)
        layout.addRow("", self._j_compare_db)
        layout.addRow("", self._j_save_ng)
        return w

    def _build_socket_panel(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(16)

        # ── 소켓 설정 ─────────────────────────────
        sock_frame = QFrame()
        sock_frame.setFrameShape(QFrame.StyledPanel)
        layout = QFormLayout(sock_frame)
        layout.setContentsMargins(12, 12, 12, 12)
        self._sock_host = QLineEdit("192.168.1.100")
        self._sock_port = QSpinBox()
        self._sock_port.setRange(1000, 65535)
        self._sock_port.setValue(5555)
        self._sock_enabled = QCheckBox("소켓 활성화")
        self._sock_enabled.setChecked(True)
        layout.addRow("호스트:", self._sock_host)
        layout.addRow("포트:", self._sock_port)
        layout.addRow("", self._sock_enabled)

        sock_lbl = QLabel("소켓 / 출력 설정")
        sock_lbl.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        outer.addWidget(sock_lbl)
        outer.addWidget(sock_frame)

        # ── 파이프라인 설정 ───────────────────────
        pipe_lbl = QLabel("파이프라인 — 차종 자동 식별")
        pipe_lbl.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        outer.addWidget(pipe_lbl)

        pipe_frame = QFrame()
        pipe_frame.setFrameShape(QFrame.StyledPanel)
        pf = QFormLayout(pipe_frame)
        pf.setContentsMargins(12, 12, 12, 12)
        pf.setSpacing(8)

        hint = QLabel(
            "트리거 → ID 카메라 촬영 → 차종 결정 → 해당 차종 검사 설정으로 검사 진행"
        )
        hint.setStyleSheet("font-size:11px; color:#777;")
        hint.setWordWrap(True)
        pf.addRow(hint)

        self._pipe_id_cam = QSpinBox()
        self._pipe_id_cam.setRange(-1, 15)
        self._pipe_id_cam.setValue(-1)
        self._pipe_id_cam.setSpecialValueText("비활성 (-1)")
        self._pipe_id_cam.setToolTip("-1 이면 자동 식별 비활성 — 현재 선택 차종으로 고정 검사")

        self._pipe_id_method = QComboBox()
        self._pipe_id_method.addItem("OCR / VIN",     "ocr")
        self._pipe_id_method.addItem("바코드 (pyzbar)", "barcode")

        pf.addRow("ID 카메라 인덱스:", self._pipe_id_cam)
        pf.addRow("식별 방법:",        self._pipe_id_method)

        # 저장 버튼
        btn_pipe_save = QPushButton("파이프라인 설정 저장")
        btn_pipe_save.clicked.connect(self._save_pipeline_config)

        outer.addWidget(pipe_frame)
        outer.addWidget(btn_pipe_save)
        outer.addStretch()

        # 앱 설정 로드
        self._load_pipeline_config()
        return w

    def _load_pipeline_config(self):
        from app.core.config import AppConfig
        cfg = AppConfig.load()
        self._sock_host.setText(cfg.socket.host)
        self._sock_port.setValue(cfg.socket.port)
        self._sock_enabled.setChecked(cfg.socket.enabled)
        self._pipe_id_cam.setValue(cfg.pipeline.id_camera_index)
        idx = self._pipe_id_method.findData(cfg.pipeline.id_method)
        if idx >= 0:
            self._pipe_id_method.setCurrentIndex(idx)

    def _save_pipeline_config(self):
        from app.core.config import AppConfig
        cfg = AppConfig.load()
        cfg.socket.host    = self._sock_host.text().strip()
        cfg.socket.port    = self._sock_port.value()
        cfg.socket.enabled = self._sock_enabled.isChecked()
        cfg.pipeline.id_camera_index = self._pipe_id_cam.value()
        cfg.pipeline.id_method       = self._pipe_id_method.currentData()
        cfg.save()
        # 실행 중인 파이프라인에 즉시 반영
        from app.ui.main_window import MainWindow
        mw = self.window()
        if isinstance(mw, MainWindow):
            mw.pipeline.id_camera_index = cfg.pipeline.id_camera_index
            mw.pipeline.id_method       = cfg.pipeline.id_method
        QMessageBox.information(self, "저장", "파이프라인 설정이 저장되었습니다.")

    # ─────────────────────────────────────────
    # 측정 항목 편집
    # ─────────────────────────────────────────
    def _add_measure_item(self):
        n = len(self.recipe.measurements)
        item = MeasurementItem(
            id=f"M{n+1}",
            name=f"측정{n+1}",
            type={"캘리퍼": "caliper", "원/홀": "circle",
                  "각도": "angle"}.get(self._tool_combo.currentText(), "caliper"),
        )
        self.recipe.measurements.append(item)
        self._refresh_measure_table()

    def _del_measure_item(self):
        row = self._measure_table.currentRow()
        if 0 <= row < len(self.recipe.measurements):
            self.recipe.measurements.pop(row)
            self._refresh_measure_table()

    def _on_measure_row_selected(self, row: int):
        if 0 <= row < len(self.recipe.measurements):
            m = self.recipe.measurements[row]
            self._me_id.setText(m.id)
            self._me_name.setText(m.name)
            self._me_nominal.setValue(m.nominal_mm)
            self._me_upper.setValue(m.upper_tol)
            self._me_lower.setValue(m.lower_tol)
            self._me_spc.setChecked(m.spc_enabled)
            self._me_cam.setValue(m.camera_index)

    def _apply_measure_edit(self):
        row = self._measure_table.currentRow()
        if 0 <= row < len(self.recipe.measurements):
            m = self.recipe.measurements[row]
            m.id = self._me_id.text()
            m.name = self._me_name.text()
            m.nominal_mm = self._me_nominal.value()
            m.upper_tol = self._me_upper.value()
            m.lower_tol = self._me_lower.value()
            m.spc_enabled = self._me_spc.isChecked()
            m.camera_index = self._me_cam.value()
            self._refresh_measure_table()

    def _refresh_measure_table(self):
        self._measure_table.setRowCount(0)
        for m in self.recipe.measurements:
            r = self._measure_table.rowCount()
            self._measure_table.insertRow(r)
            for c, val in enumerate([
                m.id, m.name, m.type,
                f"{m.nominal_mm:.3f}",
                f"+{m.upper_tol}", f"-{m.lower_tol}",
                "ON" if m.spc_enabled else "OFF",
                str(m.camera_index),
            ]):
                self._measure_table.setItem(
                    r, c, QTableWidgetItem(val)
                )

    # ─────────────────────────────────────────
    # 레시피 로드/저장
    # ─────────────────────────────────────────
    def load_recipe(self, recipe: Recipe):
        self.recipe = recipe
        self._refresh_measure_table()
        self._refresh_cam_list()
        self._j_vehicle_db.setText(recipe.judgement.vehicle_db_path)
        self._j_compare_db.setChecked(recipe.ocr.compare_vehicle_db)
        self._j_save_ng.setChecked(recipe.judgement.save_ng_image)
        if hasattr(self, "_trigger_page"):
            from app.core.trigger_manager import TriggerRepository
            self._trigger_page.load_triggers(
                TriggerRepository.instance().all,
                cam_count=len(recipe.cameras),
            )

    def load_vehicle_type(self, vt) -> None:
        """MainWindow에서 차종 전환 시 호출."""
        self._active_vt = vt
        self.load_recipe(vt.to_recipe())

    def _save_recipe(self):
        try:
            # 각 패널의 현재 폼 값을 recipe에 먼저 반영 (적용 버튼을 안 눌렀어도)
            if hasattr(self, "_cam_list") and self._cam_list.currentRow() >= 0:
                self._cam_apply()
            if hasattr(self, "_tool_list") and self._tool_list.currentRow() >= 0:
                self._tool_apply()
            self._apply_measure_edit()

            self.recipe.judgement.vehicle_db_path = self._j_vehicle_db.text()
            self.recipe.ocr.compare_vehicle_db    = self._j_compare_db.isChecked()
            self.recipe.judgement.save_ng_image   = self._j_save_ng.isChecked()

            if self._active_vt is not None:
                # ★ Recipe → VehicleType 반영 후 저장
                self._active_vt.apply_recipe(self.recipe)
                from app.core.vehicle_type import VehicleTypeRepository
                from app.camera.manager import CameraRepository
                CameraRepository.instance().save()
                VehicleTypeRepository().update(self._active_vt)
                self.vehicle_type_saved.emit(self._active_vt)
                # 차종 탭 목록 갱신
                if hasattr(self, "_vehicle_type_page"):
                    self._vehicle_type_page.reload_repo()
                QMessageBox.information(self, "저장", "차종 설정이 저장되었습니다.")
            else:
                QMessageBox.warning(self, "저장", "활성 차종이 없어 저장할 수 없습니다.")
        except Exception as e:
            QMessageBox.critical(self, "오류", str(e))
