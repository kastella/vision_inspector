"""
app/ui/pages/manual_inspect_page.py
수동 검사 탭 — 폴더 열기 → 이미지 리스트 → 선택/전체 검사
엔진: 딥러닝 | 바코드 | 블롭 | 패턴 | 레시피 툴에서 불러오기
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QObject, QPoint, QRect, QEvent
from PySide6.QtGui import QPixmap, QImage, QFont, QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QWidget, QLineEdit,
    QSizePolicy, QListWidgetItem,
    QAbstractItemView, QMessageBox,
)
from app.core.last_dir import open_file, open_dir
from app.ui._ui_loader import load_ui

logger = logging.getLogger(__name__)

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_MARK_NONE = "  "
_MARK_OK   = "✓ "
_MARK_NG   = "✗ "

_COLOR_OK   = QColor("#4caf50")
_COLOR_NG   = QColor("#f44336")
_COLOR_NONE = QColor("#c9d1d9")

_UI_PATH = Path(__file__).parent / "manual_inspect_page.ui"


# ── PyTorch (.pt) 직접 추론 워커 ────────────────────
class _PtWorker(QObject):
    """ultralytics YOLO .pt 모델을 직접 로드하여 추론.
    ONNX 변환 없이 학습 직후 바로 테스트 가능."""
    result   = Signal(str, list)
    error    = Signal(str)
    finished = Signal()

    def __init__(self, model_path: str, img_path: str, conf_thr: float):
        super().__init__()
        self.model_path = model_path
        self.img_path   = img_path
        self.conf_thr   = conf_thr

    def run(self):
        try:
            from ultralytics import YOLO
            model = YOLO(self.model_path)
            results = model.predict(
                source=self.img_path,
                conf=0.001,          # 진단용 — 최대한 낮게
                iou=0.45,
                verbose=False,
            )
            if not results:
                self.result.emit(self.img_path, [])
                return

            r = results[0]
            task = getattr(model.model, "task", None) or ""

            # ── 분류 모델 ──
            if task == "classify" or (hasattr(r, "probs") and r.probs is not None):
                probs = r.probs
                top1  = int(probs.top1)
                conf  = float(probs.top1conf)
                names = r.names or {}
                cls_name = names.get(top1, str(top1))
                if conf >= self.conf_thr:
                    self.result.emit(self.img_path, [
                        (cls_name, conf, "classify", 0, 0, 0, 0)
                    ])
                else:
                    self.result.emit(self.img_path, [
                        ("__diag__", conf, "diag",
                         f"mode=classify raw_max={conf:.4f} task={task}", 0, 0, 0)
                    ])
                return

            # ── 검출 모델 ──
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                self.result.emit(self.img_path, [
                    ("__diag__", 0.0, "diag",
                     f"mode=detect boxes=0 task={task}", 0, 0, 0)
                ])
                return

            raw_max = float(boxes.conf.max()) if len(boxes.conf) else 0.0
            names = r.names or {}

            # conf 필터 + 클래스별 최고만
            best = {}
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                if conf < self.conf_thr:
                    continue
                cid = int(boxes.cls[i])
                cls_name = names.get(cid, str(cid))
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                item = (cls_name, conf, "detect",
                        int(x1), int(y1), int(x2), int(y2))
                if cls_name not in best or conf > best[cls_name][1]:
                    best[cls_name] = item

            if best:
                self.result.emit(self.img_path, list(best.values()))
            else:
                n = len(boxes)
                mean_s = float(boxes.conf.mean()) if n else 0.0
                self.result.emit(self.img_path, [
                    ("__diag__", raw_max, "diag",
                     f"mode=detect boxes={n} raw_max={raw_max:.4f} "
                     f"mean={mean_s:.4f} task={task}", 0, 0, 0)
                ])
        except Exception as e:
            logger.exception(e)
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ── 딥러닝 추론 워커 (분류 + 검출 통합) ────────────────
class _DLWorker(QObject):
    # img_path, [(class_name, conf, source, x1, y1, x2, y2), ...]
    result = Signal(str, list)
    error  = Signal(str)
    finished = Signal()

    def __init__(self, adapter, img_path: str, conf_thr: float):
        super().__init__()
        self.adapter  = adapter
        self.img_path = img_path
        self.conf_thr = conf_thr

    def run(self):
        try:
            import cv2

            raw = np.frombuffer(Path(self.img_path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                self.error.emit("이미지를 읽을 수 없습니다.")
                return
            from app.core.inspection_result import CameraFrame
            frame = self.adapter.infer(
                img, CameraFrame(camera_index=0, camera_label="manual", image=img))

            # 어댑터의 raw 출력 통계 (postprocess에서 설정)
            diag = getattr(self.adapter, "_diag", {}) or {}
            raw_max = diag.get("raw_max", 0.0)

            all_items = [(d.class_name, d.confidence, d.source, *d.bbox_px)
                         for d in frame.detections
                         if d.confidence >= self.conf_thr]
            # 클래스당 최고 confidence 1개만 남김
            best = {}
            for it in all_items:
                cls = it[0]
                if cls not in best or it[1] > best[cls][1]:
                    best[cls] = it
            items = list(best.values())
            # items가 비어있어도 어댑터 진단 정보를 전달
            if items:
                self.result.emit(self.img_path, items)
            else:
                # diag sentinel: cls_name 자리에 __diag__, conf에 raw_max,
                # source에 "diag", bbox 자리에 진단 문자열 페이로드
                payload_str = (
                    f"mode={diag.get('mode', '?')} "
                    f"shape={diag.get('output_shape', '?')} "
                    f"boxes={diag.get('num_boxes', '-')} "
                    f"classes={diag.get('num_classes', '-')} "
                    f"nan={diag.get('has_nan', '-')} "
                    f"mean={diag.get('score_mean', 0.0):.4f}"
                )
                self.result.emit(self.img_path, [
                    ("__diag__", float(raw_max), "diag", payload_str, 0, 0, 0)
                ])
        except Exception as e:
            logger.exception(e)
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ── Grad-CAM 워커 ────────────────────────────────────
class _GradCAMWorker(QObject):
    # heatmap 은 원본 크기의 float32 (0~1) — 페이지에서 캐시·블렌딩에 사용
    result   = Signal(str, object, object, str)  # img_path, heatmap, overlay, text_info
    error    = Signal(str)
    finished = Signal()

    def __init__(self, pt_path: str, img_path: str, roi: list | None = None):
        super().__init__()
        self.pt_path  = pt_path
        self.img_path = img_path
        self.roi      = roi

    def run(self):
        try:
            from app.inference.gradcam import run_gradcam_auto
            r = run_gradcam_auto(
                pt_path=self.pt_path,
                img_path=self.img_path,
                roi=self.roi,
            )
            bar_width = 28
            lines = [f"[Grad-CAM]  {Path(self.img_path).name}\n"]
            lines.append(f"  타겟 레이어: SPPF / 마지막 Conv2d")
            lines.append(f"  예측: {r.pred_cls}  ({r.pred_conf*100:.1f}%)\n")
            for i, (cls, prob) in enumerate(zip(r.class_names, r.probs)):
                filled = int(prob * bar_width)
                bar = "█" * filled + "░" * (bar_width - filled)
                marker = " ◀" if i == r.pred_idx else ""
                lines.append(f"  {i}. {cls:<12s}  {bar}  {prob*100:.1f}%{marker}")
            lines.append("")
            lines.append("  히트맵: 빨강 = 주시 영역, 파랑 = 무시 영역")
            self.result.emit(self.img_path, r.heatmap, r.overlay, "\n".join(lines))
        except Exception as e:
            logger.exception(e)
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ── 어댑터 기반 워커 (딥러닝 외 엔진) ────────────────
class _AdapterWorker(QObject):
    """barcode / blob / pattern 등 어댑터 엔진용 워커."""
    result  = Signal(str, object, list, str)  # img_path, overlay_np, detections, verdict
    error   = Signal(str)
    finished = Signal()

    def __init__(self, inf_cfg, img_path: str):
        super().__init__()
        self.inf_cfg  = inf_cfg
        self.img_path = img_path

    def run(self):
        try:
            import cv2
            from app.inference.adapter import create_adapter
            from app.core.inspection_result import CameraFrame

            raw = np.frombuffer(Path(self.img_path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                self.error.emit("이미지를 읽을 수 없습니다.")
                return

            adapter = create_adapter(self.inf_cfg, camera_index=0)
            adapter.load()
            cam_frame = CameraFrame(camera_index=0, camera_label="manual", image=img)
            cam_frame = adapter.infer(img, cam_frame)
            adapter.unload()

            overlay = cam_frame.result_image if cam_frame.result_image is not None else img
            dets = [(d.class_name, d.confidence, *d.bbox_px) for d in cam_frame.detections]
            verdict = "OK" if dets else "NG  (미검출)"

            self.result.emit(self.img_path, overlay, dets, verdict)
        except Exception as e:
            logger.exception(e)
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ── 이미지 뷰어 (줌·팬·핀치·더블클릭 리셋) ─────────────
class _ImageView(QWidget):
    """
    줌·팬·핀치 지원 인터랙티브 이미지 뷰어.
    · 스크롤 휠 / 트랙패드: 줌
    · 핀치 (macOS): ZoomNativeGesture
    · 좌클릭 드래그: 패닝 (일반 모드) / 크롭 ROI 선택 (crop_mode)
    · 더블클릭: 줌·패닝 리셋 (fit)
    """

    # image-space x, y, w, h
    cropRoiSelected = Signal(int, int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(160, 90)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_AcceptTouchEvents, True)

        self._pix: QPixmap | None = None
        self._orig_w = 1
        self._orig_h = 1

        self._zoom: float = 1.0
        self._pan: QPoint = QPoint(0, 0)
        self._offset: QPoint = QPoint(0, 0)
        self._eff_scale: float = 1.0

        self._pan_start: QPoint | None = None
        self._pan_base: QPoint = QPoint(0, 0)

        # crop ROI 드래그 모드
        self._crop_mode: bool = False
        self._crop_start: QPoint | None = None
        self._crop_rect: QRect | None = None  # widget-space preview rect

    # ── 공개 API ──────────────────────────────────
    def set_cv2(self, img: np.ndarray):
        h, w = img.shape[:2]
        rgb = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self._pix = QPixmap.fromImage(qimg)
        self._orig_w, self._orig_h = w, h
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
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
        self._pan = QPoint(0, 0)
        self.update()

    def fit(self):
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self.update()

    def set_crop_mode(self, on: bool):
        """크롭 ROI 선택 모드 토글. on=True 이면 드래그로 사각형 선택."""
        self._crop_mode = on
        self._crop_start = None
        self._crop_rect = None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()

    def _widget_to_image(self, pt: QPoint) -> tuple[int, int]:
        scale = max(self._eff_scale, 1e-6)
        ix = (pt.x() - self._offset.x()) / scale
        iy = (pt.y() - self._offset.y()) / scale
        return int(ix), int(iy)

    # ── 줌 ───────────────────────────────────────
    def _apply_zoom(self, factor: float, pos: QPoint):
        if not self._pix:
            return
        new_zoom = max(0.1, min(30.0, self._zoom * factor))
        fw = self.width() / max(self._orig_w, 1)
        fh = self.height() / max(self._orig_h, 1)
        base = min(fw, fh)
        old_s = base * self._zoom
        new_s = base * new_zoom
        img_x = (pos.x() - self._offset.x()) / max(old_s, 1e-6)
        img_y = (pos.y() - self._offset.y()) / max(old_s, 1e-6)
        nsw = max(1, int(self._orig_w * new_s))
        nsh = max(1, int(self._orig_h * new_s))
        self._pan = QPoint(
            pos.x() - int(img_x * new_s) - (self.width() - nsw) // 2,
            pos.y() - int(img_y * new_s) - (self.height() - nsh) // 2,
        )
        self._zoom = new_zoom
        self.update()

    # ── 마우스 이벤트 ─────────────────────────────
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self._pix:
            return
        if self._crop_mode:
            self._crop_start = e.position().toPoint()
            self._crop_rect = None
        else:
            self._pan_start = e.position().toPoint()
            self._pan_base = QPoint(self._pan)
            self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        pt = e.position().toPoint()
        if self._crop_mode and self._crop_start:
            x1 = min(self._crop_start.x(), pt.x())
            y1 = min(self._crop_start.y(), pt.y())
            x2 = max(self._crop_start.x(), pt.x())
            y2 = max(self._crop_start.y(), pt.y())
            self._crop_rect = QRect(x1, y1, x2 - x1, y2 - y1)
            self.update()
        elif self._pan_start:
            self.setCursor(Qt.ClosedHandCursor)
            self._pan = self._pan_base + (pt - self._pan_start)
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self._crop_mode and self._crop_start:
            pt = e.position().toPoint()
            if self._pix:
                sx, sy = self._widget_to_image(self._crop_start)
                ex, ey = self._widget_to_image(pt)
                x = min(sx, ex); y = min(sy, ey)
                w = abs(ex - sx); h = abs(ey - sy)
                if w > 4 and h > 4:
                    self.cropRoiSelected.emit(x, y, w, h)
            self._crop_start = None
            self._crop_rect = None
            self.update()
        elif self._pan_start:
            self._pan_start = None
            self.setCursor(Qt.CrossCursor if self._crop_mode else Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and not self._crop_mode:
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

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return w * 9 // 16

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update()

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

        fw = self.width() / max(self._orig_w, 1)
        fh = self.height() / max(self._orig_h, 1)
        self._eff_scale = min(fw, fh) * self._zoom
        sw = max(1, int(self._orig_w * self._eff_scale))
        sh = max(1, int(self._orig_h * self._eff_scale))
        ox = (self.width() - sw) // 2 + self._pan.x()
        oy = (self.height() - sh) // 2 + self._pan.y()
        self._offset = QPoint(ox, oy)

        pix = self._pix.scaled(sw, sh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        p.drawPixmap(ox, oy, pix)

        if abs(self._zoom - 1.0) > 0.01:
            p.setPen(QPen(QColor(200, 200, 200, 200)))
            p.setFont(QFont("Arial", 10))
            p.drawText(8, self.height() - 8, f"{self._zoom * 100:.0f}%")

        # 크롭 ROI 드래그 프리뷰
        if self._crop_mode:
            if self._crop_rect and self._crop_rect.width() > 2:
                pen = QPen(QColor(255, 165, 0), 2, Qt.DashLine)
                p.setPen(pen)
                p.setBrush(QColor(255, 165, 0, 30))
                p.drawRect(self._crop_rect)
            # 모드 힌트
            p.setPen(QPen(QColor(255, 165, 0)))
            p.setFont(QFont("Arial", 11))
            p.drawText(8, 20, "📐 드래그해서 크롭 영역 지정")

        p.end()


# ── 메인 위젯 ────────────────────────────────────
class ManualInspectPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._recipe = None
        self._thread: QThread | None = None
        self._worker = None
        self._results: dict[str, tuple[str, str, float]] = {}
        self._batch_mode  = False
        self._batch_queue: list[str] = []
        self._batch_idx   = 0
        self._cached_adapter = None
        self._cached_model_path = ""
        # Grad-CAM 토글 모드 상태
        self._gradcam_on: bool = False
        self._cam_cache: dict[str, np.ndarray] = {}      # path -> heatmap (float32 0~1)
        self._cam_thread: QThread | None = None
        self._cam_worker = None
        self._cam_pending_path: str = ""
        self._current_img_path: str = ""
        self._base_display_img: np.ndarray | None = None  # 히트맵 블렌딩 전 베이스
        # 최근 검출 결과 (크롭 ROI 기준점 계산용)
        self._last_det_items: list = []   # [(cls, conf, src, x1,y1,x2,y2), ...]
        self._build_ui()

    # ── 레시피 연결 ───────────────────────────────
    def load_recipe(self, recipe):
        self._recipe = recipe
        self._refresh_tool_combo()

    def _refresh_tool_combo(self):
        self._tool_combo.blockSignals(True)
        self._tool_combo.clear()
        self._tool_combo.addItem("(툴 선택 안 함)", None)
        if self._recipe:
            for t in self._recipe.tools:
                label = f"CAM{t.camera_index}  {t.name}  [{t.engine}]"
                self._tool_combo.addItem(label, t)
        self._tool_combo.blockSignals(False)

    def _on_tool_selected(self, idx: int):
        tool = self._tool_combo.currentData()
        if tool is None:
            self._crop_offset_lbl.setText("")
            return
        self._load_tool(tool)
        self._refresh_crop_offset_label(tool)

    def _load_tool(self, tool):
        """레시피 툴 설정을 UI에 반영."""
        # 엔진 콤보 전환
        engine = getattr(tool, "engine", "yolo")
        ei = self._engine_combo.findData(engine)
        if ei >= 0:
            self._engine_combo.setCurrentIndex(ei)

        kv = self._parse_kv(tool.ok_classes)

        if engine == "yolo":
            self._dl_model.setText(getattr(tool, "model_path", ""))
            self._dl_conf.setValue(tool.confidence_threshold)
            self._dl_device.setCurrentText(tool.device)
            self._dl_ok_cls.setText(", ".join(tool.ok_classes))

        elif engine == "barcode":
            self._bc_patterns.setText(", ".join(tool.ok_classes))

        elif engine == "blob":
            self._blob_lo.setValue(int(kv.get("lo", 0)))
            self._blob_hi.setValue(int(kv.get("hi", 255)))
            self._blob_min.setValue(int(kv.get("min", 0)))
            self._blob_max.setValue(int(kv.get("max", 1_000_000)))
            roi = list(getattr(tool, "roi", []))
            self._blob_roi_edit.setText(",".join(str(v) for v in roi) if len(roi) == 4 else "")

        elif engine == "pattern":
            self._pat_template.setText(getattr(tool, "model_path", ""))
            self._pat_conf.setValue(tool.confidence_threshold)
            roi = list(getattr(tool, "roi", []))
            self._pat_roi_edit.setText(",".join(str(v) for v in roi) if len(roi) == 4 else "")

    @staticmethod
    def _parse_kv(ok_classes: list) -> dict:
        result = {}
        for item in ok_classes:
            if "=" in item:
                k, _, v = item.partition("=")
                result[k.strip().lower()] = v.strip()
        return result

    # ── UI 구성 ──────────────────────────────────
    def _build_ui(self):
        load_ui(self, _UI_PATH, custom_widgets=[_ImageView])

        # userData injection (Qt Designer does not support userData)
        self._tool_combo.clear()
        self._tool_combo.addItem("(툴 선택 안 함)", None)

        self._engine_combo.clear()
        self._engine_combo.addItem("딥러닝  (분류/검출)", "yolo")
        self._engine_combo.addItem("바코드 인식",     "barcode")
        self._engine_combo.addItem("블롭 검출",       "blob")
        self._engine_combo.addItem("패턴 매칭",       "pattern")

        self.h_splitter.setSizes([300, 900])
        self._img_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._result_box.setFont(QFont("Courier New", 13))

        # signal connections
        self._tool_combo.currentIndexChanged.connect(self._on_tool_selected)
        self._engine_combo.currentIndexChanged.connect(self._param_stack.setCurrentIndex)
        self._dl_model.textChanged.connect(self._invalidate_cache)
        self.btn_dl_model_browse.clicked.connect(self._browse_dl_model)
        self.btn_pat_template_browse.clicked.connect(
            lambda: self._browse_file(
                self._pat_template, "이미지 파일 (*.png *.jpg *.jpeg *.bmp)"
            )
        )
        self.btn_folder.clicked.connect(self._open_folder)
        self._img_list.currentRowChanged.connect(self._on_list_row_changed)
        self._btn_run.clicked.connect(self._run_selected)
        self._btn_all.clicked.connect(self._run_all)
        self._btn_gradcam.toggled.connect(self._on_gradcam_toggled)
        self._btn_crop_roi.toggled.connect(self._on_crop_roi_toggled)
        self._btn_abort.clicked.connect(self._abort_batch)
        self._img_view.cropRoiSelected.connect(self._on_crop_roi_selected)


    # ── 파일 선택 유틸 ────────────────────────────
    def _browse_dl_model(self):
        path, _ = open_file(
            self, "모델 파일 선택", "manual_dl_model",
            "모델 (*.onnx *.pt);;ONNX (*.onnx);;PyTorch (*.pt)"
        )
        if path:
            self._dl_model.setText(path)

    def _browse_file(self, target: QLineEdit, filt: str):
        path, _ = open_file(self, "파일 선택", "manual_misc_file", filt)
        if path:
            target.setText(path)

    # ── 폴더 열기 ─────────────────────────────────
    def _open_folder(self):
        folder = open_dir(self, "이미지 폴더 선택", "manual_image_folder")
        if not folder:
            return
        self._folder_edit.setText(folder)
        self._load_folder(Path(folder))

    def _load_folder(self, folder: Path):
        self._img_list.clear()
        self._results.clear()
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        for f in files:
            item = QListWidgetItem(f"  {f.name}")
            item.setData(Qt.UserRole, str(f))
            item.setForeground(QBrush(_COLOR_NONE))
            self._img_list.addItem(item)
        self._update_summary()
        if files:
            self._img_list.setCurrentRow(0)

    # ── 목록 선택 이벤트 ──────────────────────────
    def _on_list_row_changed(self, row: int):
        item = self._img_list.item(row)
        if item is None:
            return
        path = item.data(Qt.UserRole)
        if not path:
            return

        # 이미지를 ndarray 로 로드해 베이스 저장 + (모드 시) CAM 블렌딩
        import cv2
        raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is not None:
            self._display_image(path, img)
        else:
            self._img_view.set_path(path)
            self._current_img_path = path
            self._base_display_img = None

        if path in self._results:
            verdict, cls_name, conf = self._results[path]
            self._show_cached_result(verdict, cls_name, conf)
        else:
            self._result_box.clear()

        # Grad-CAM 모드 켜져 있으면 해당 이미지 히트맵 요청
        if self._gradcam_on:
            self._request_cam_for(path)

    # ── 검사 실행 ─────────────────────────────────
    def _run_selected(self):
        selected = sorted({idx.row() for idx in self._img_list.selectedIndexes()})
        if not selected:
            row = self._img_list.currentRow()
            if row < 0:
                QMessageBox.warning(self, "경고", "이미지를 먼저 선택하세요.")
                return
            selected = [row]
        paths = [self._img_list.item(r).data(Qt.UserRole)
                 for r in selected if self._img_list.item(r)]
        self._start_batch(paths)

    def _run_all(self):
        paths = [self._img_list.item(i).data(Qt.UserRole)
                 for i in range(self._img_list.count())
                 if self._img_list.item(i)]
        if not paths:
            QMessageBox.warning(self, "경고", "이미지 목록이 비어 있습니다.")
            return
        self._start_batch(paths)

    def _start_batch(self, paths: list[str]):
        engine = self._engine_combo.currentData()
        if engine == "yolo" and not self._dl_model.text().strip():
            QMessageBox.warning(self, "경고", "모델 파일을 먼저 지정하세요.")
            return
        if engine == "pattern" and not self._pat_template.text().strip():
            QMessageBox.warning(self, "경고", "패턴 템플릿 파일을 먼저 지정하세요.")
            return

        self._batch_mode  = True
        self._batch_queue = paths
        self._batch_idx   = 0
        self._btn_run.setEnabled(False)
        self._btn_all.setEnabled(False)
        self._btn_abort.setEnabled(True)
        self._busy_bar.show()
        self._run_next()

    def _run_next(self):
        if self._batch_idx >= len(self._batch_queue):
            self._finish_batch()
            return
        img_path = self._batch_queue[self._batch_idx]
        self._select_item_by_path(img_path)
        self._run_inference(img_path)

    def _abort_batch(self):
        self._batch_mode  = False
        self._batch_queue = []
        self._batch_idx   = 0
        self._finish_batch()

    def _finish_batch(self):
        self._batch_mode = False
        self._btn_run.setEnabled(True)
        self._btn_all.setEnabled(True)
        self._btn_abort.setEnabled(False)
        self._busy_bar.hide()
        self._update_summary()

    # ── 어댑터 캐싱 ─────────────────────────────────
    def _ensure_adapter_loaded(self, model_path: str):
        """OnnxAdapter를 한번만 로드하고 재사용한다.
        어댑터의 conf는 0.01로 고정하고 실제 필터링은 _DLWorker에서 수행 —
        임계값 미달일 때도 raw 최고점수 진단이 가능하게 하기 위함."""
        if self._cached_adapter is not None and self._cached_model_path == model_path:
            return self._cached_adapter
        from app.inference.adapter import OnnxAdapter
        from app.core.recipe import InferenceConfig
        cfg = InferenceConfig(
            engine="yolo",
            model_path=model_path,
            confidence_threshold=0.01,   # 진단용 — raw max 파악 가능
        )
        adapter = OnnxAdapter(cfg, camera_index=0)
        adapter.load()
        self._cached_adapter = adapter
        self._cached_model_path = model_path
        logger.info("OnnxAdapter 로드 완료: %s", model_path)
        return self._cached_adapter

    # ── 단일 추론 실행 ────────────────────────────
    def _run_inference(self, img_path: str):
        engine = self._engine_combo.currentData()

        self._result_box.setPlainText(f"추론 중…\n{Path(img_path).name}")

        if engine == "yolo":
            model_path = self._dl_model.text().strip()

            # .pt → ultralytics 직접 추론 (ONNX 경유 불필요)
            if model_path.lower().endswith(".pt"):
                worker = _PtWorker(
                    model_path=model_path,
                    img_path=img_path,
                    conf_thr=self._dl_conf.value(),
                )
            else:
                # .onnx — OnnxAdapter 사용
                try:
                    adapter = self._ensure_adapter_loaded(model_path)
                except Exception as e:
                    logger.exception("어댑터 로드 실패")
                    self._result_box.setPlainText(f"[오류] 모델 로드 실패\n{e}")
                    if self._batch_mode:
                        self._finish_batch()
                    return
                worker = _DLWorker(
                    adapter=adapter,
                    img_path=img_path,
                    conf_thr=self._dl_conf.value(),
                )
            thread = QThread()
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.result.connect(self._on_dl_result)
            worker.error.connect(self._on_error)
            worker.finished.connect(thread.quit)
            thread.finished.connect(self._on_done)
        else:
            inf_cfg = self._build_inf_cfg(engine, img_path)
            worker  = _AdapterWorker(inf_cfg=inf_cfg, img_path=img_path)
            thread  = QThread()
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.result.connect(self._on_adapter_result)
            worker.error.connect(self._on_error)
            worker.finished.connect(thread.quit)
            thread.finished.connect(self._on_done)

        self._worker = worker
        self._thread = thread
        thread.start()

    def _build_inf_cfg(self, engine: str, img_path: str):
        from app.core.recipe import InferenceConfig

        roi = []
        ok_classes = []
        model_path = ""
        conf = 0.6

        if engine == "barcode":
            ok_classes = [p.strip() for p in self._bc_patterns.text().split(",")
                          if p.strip()]

        elif engine == "blob":
            ok_classes = [
                f"lo={self._blob_lo.value()}",
                f"hi={self._blob_hi.value()}",
                f"min={self._blob_min.value()}",
                f"max={self._blob_max.value()}",
            ]
            roi = self._parse_roi(self._blob_roi_edit.text())

        elif engine == "pattern":
            model_path = self._pat_template.text().strip()
            conf       = self._pat_conf.value()
            roi        = self._parse_roi(self._pat_roi_edit.text())

        return InferenceConfig(
            engine=engine,
            model_path=model_path,
            confidence_threshold=conf,
            roi=roi,
            ok_classes=ok_classes,
        )

    @staticmethod
    def _parse_roi(text: str) -> list:
        try:
            parts = [float(v.strip()) for v in text.split(",")]
            return parts if len(parts) == 4 else []
        except ValueError:
            return []

    # ── 결과 수신 ─────────────────────────────────
    def _on_dl_result(self, img_path: str, items: list):
        """딥러닝 결과 수신 — items: [(cls_name, conf, source, x1, y1, x2, y2), ...]"""
        # 진단 sentinel: 임계값 미달 또는 출력 없음
        if items and items[0][2] == "diag":
            raw_max = items[0][1]
            diag_str = items[0][3] if len(items[0]) > 3 else ""
            thr = self._dl_conf.value()
            if raw_max > 0:
                lines = [
                    f"결과 없음 — 임계값 {thr:.2f} 미달",
                    f"모델 최고 점수: {raw_max * 100:.2f}%",
                    "",
                    f"힌트: 신뢰도를 {max(0.01, raw_max - 0.05):.2f} 이하로 낮춰 보세요.",
                ]
            else:
                lines = [
                    "결과 없음 — 모델이 유효 점수 0",
                    "",
                    "가능한 원인:",
                    "  • 완전 미학습 (mAP≈0 체크포인트)",
                    "  • 입력 채널 불일치 (RGB/GRAY)",
                    "  • letterbox 이전 전처리 차이",
                    "  • 출력 포맷이 (1,4+C,N) 아닐 수 있음",
                ]
            lines.append("")
            lines.append(f"[진단] {diag_str}")
            self._result_box.setPlainText("\n".join(lines))
            self._set_item_result(img_path, "NG", f"raw={raw_max:.2f}", raw_max)
            return

        if not items:
            self._result_box.setPlainText(
                "결과 없음\n"
                "어댑터가 진단 정보 없이 빈 결과를 반환했습니다."
            )
            self._set_item_result(img_path, "NG", "—", 0.0)
            return

        # source 로 분류/검출 판별
        is_detect = any(it[2] == "detect" for it in items)

        ok_cls = [c.strip() for c in self._dl_ok_cls.text().split(",") if c.strip()]
        top_cls, top_conf = items[0][0], items[0][1]

        if is_detect:
            # ── 검출 결과: 바운딩 박스 오버레이 ──
            self._last_det_items = items
            self._overlay_detect_result(img_path, items, ok_cls)
            bar_width = 28
            lines = [f"[검출]  {Path(img_path).name}  —  {len(items)}개\n"]
            for cls_name, conf, source, x1, y1, x2, y2 in items:
                is_ok = not ok_cls or cls_name in ok_cls
                tag = "OK" if is_ok else "NG"
                lines.append(f"  [{tag}]  {cls_name:<16s}  {conf*100:.1f}%  "
                             f"({x1},{y1})-({x2},{y2})")
            self._result_box.setPlainText("\n".join(lines))
            # 판정: OK 클래스가 1개라도 검출되면 OK
            if ok_cls:
                verdict = "OK" if any(it[0] in ok_cls for it in items) else "NG"
            else:
                verdict = "OK" if items else "NG"
        else:
            # ── 분류 결과: 확률 바 오버레이 ──
            self._overlay_classify_result(img_path, items)
            bar_width = 28
            lines = [f"[분류]  {Path(img_path).name}\n"]
            for rank, (cls_name, conf, *_) in enumerate(items, 1):
                filled = int(conf * bar_width)
                bar = "█" * filled + "░" * (bar_width - filled)
                lines.append(f"  {rank}.  {cls_name:<20s}  {bar}  {conf*100:.1f}%")
            self._result_box.setPlainText("\n".join(lines))
            verdict = "OK" if (not ok_cls or top_cls in ok_cls) else "NG"

        self._set_item_result(img_path, verdict, top_cls, top_conf)

    def _on_adapter_result(self, img_path: str, overlay: np.ndarray,
                           dets: list, verdict: str):
        self._display_image(img_path, overlay)
        engine = self._engine_combo.currentData()
        lines  = [f"[{engine}]  {Path(img_path).name}\n"]
        for cls_name, conf, *bbox in dets:
            lines.append(f"  {cls_name}  conf={conf:.3f}")
        self._result_box.setPlainText("\n".join(lines) if lines else "(결과 없음)")

        is_ok = verdict == "OK"
        top_cls  = dets[0][0] if dets else "—"
        top_conf = dets[0][1] if dets else 0.0
        self._set_item_result(img_path, "OK" if is_ok else "NG", top_cls, top_conf)

    def _on_error(self, msg: str):
        self._result_box.setPlainText(f"[오류]\n{msg}")
        if self._batch_queue and self._batch_idx < len(self._batch_queue):
            img_path = self._batch_queue[self._batch_idx]
            self._set_item_result(img_path, "오류", msg[:30], 0.0)

    def _on_done(self):
        self._worker = None
        self._thread = None
        if self._batch_mode:
            self._batch_idx += 1
            self._run_next()
        else:
            self._busy_bar.hide()
            self._btn_run.setEnabled(True)
            self._btn_all.setEnabled(True)
            self._update_summary()

    # ── 유틸 ──────────────────────────────────────
    def _set_item_result(self, img_path: str,
                         verdict: str, cls_name: str, conf: float):
        self._results[img_path] = (verdict, cls_name, conf)
        fname = Path(img_path).name
        if verdict == "OK":
            mark, color = _MARK_OK, _COLOR_OK
        elif verdict == "NG":
            mark, color = _MARK_NG, _COLOR_NG
        else:
            mark, color = "! ", QColor("#ffb347")

        for i in range(self._img_list.count()):
            item = self._img_list.item(i)
            if item and item.data(Qt.UserRole) == img_path:
                cls_str = f"  [{cls_name}  {conf*100:.0f}%]" if cls_name != "—" else ""
                item.setText(f"{mark}{fname}{cls_str}")
                item.setForeground(QBrush(color))
                break

    def _select_item_by_path(self, img_path: str):
        for i in range(self._img_list.count()):
            item = self._img_list.item(i)
            if item and item.data(Qt.UserRole) == img_path:
                self._img_list.setCurrentRow(i)
                break

    def _show_cached_result(self, verdict: str, cls_name: str, conf: float):
        self._result_box.setPlainText(
            f"[캐시됨]  ← 실행 버튼으로 재추론 가능\n\n"
            f"  판정:  {verdict}\n  클래스: {cls_name}\n  신뢰도: {conf*100:.1f}%"
        )

    def _invalidate_cache(self, *_):
        """모델·엔진 파라미터 변경 시 이전 추론 결과를 버려 재추론 가능하게 함."""
        self._cached_adapter = None
        self._cached_model_path = ""
        if not self._results:
            return
        self._results.clear()
        # 리스트 아이템 색상·라벨 초기화
        for i in range(self._img_list.count()):
            item = self._img_list.item(i)
            if item is None:
                continue
            fname = Path(item.data(Qt.UserRole)).name
            item.setText(f"  {fname}")
            item.setForeground(QBrush(_COLOR_NONE))
        self._result_box.clear()
        self._update_summary()

    def _update_summary(self):
        total = self._img_list.count()
        ok    = sum(1 for v in self._results.values() if v[0] == "OK")
        ng    = sum(1 for v in self._results.values() if v[0] == "NG")
        done  = len(self._results)
        self._summary_lbl.setText(
            f"총 {total}장  |  검사완료 {done}  |  OK {ok}  NG {ng}  미검사 {total - done}"
        )

    # ── Grad-CAM 토글 모드 ────────────────────────
    def _resolve_pt_for_gradcam(self) -> str | None:
        """현재 모델 경로에서 Grad-CAM 용 .pt 를 찾는다. 실패 시 경고 후 None."""
        model_path = self._dl_model.text().strip()
        if not model_path:
            QMessageBox.warning(self, "경고", "모델 파일을 먼저 지정하세요.")
            return None
        if model_path.lower().endswith(".onnx"):
            from app.inference.gradcam import find_checkpoint_for_onnx
            pt_path = find_checkpoint_for_onnx(model_path)
            if not pt_path:
                QMessageBox.warning(
                    self, "경고",
                    "Grad-CAM은 PyTorch 체크포인트(.pt)가 필요합니다.\n"
                    f"ONNX 파일과 같은 폴더에 .pt 파일이 없습니다:\n"
                    f"{Path(model_path).parent}"
                )
                return None
            return pt_path
        return model_path

    def _onnx_roi(self) -> list | None:
        """현재 선택 모델의 ROI 를 찾는다 (주시영역).
        우선순위:
          1) 현재 선택된 레시피 툴의 roi (가장 권위 있는 소스)
          2) 모델이 .onnx → 해당 ONNX 메타
          3) 모델이 .pt   → 같은 폴더의 sibling .onnx 메타
          4) 모델이 .pt   → 체크포인트 dict 의 "roi" 키 (tv_trainer 저장 포맷)
        못 찾으면 None.
        """
        # 1) 레시피 툴의 ROI 우선
        try:
            tool = self._tool_combo.currentData()
            if tool is not None:
                r = list(getattr(tool, "roi", []) or [])
                if len(r) == 4 and any(v != 0 for v in r):
                    return r
        except Exception:
            pass

        model_path = self._dl_model.text().strip()
        if not model_path:
            return None

        def _read_onnx_roi(p: str) -> list | None:
            try:
                import onnxruntime as ort
                import ast
                s = ort.InferenceSession(p)
                raw = s.get_modelmeta().custom_metadata_map.get("roi", "")
                r = ast.literal_eval(raw) if raw else None
                return r if r and len(r) == 4 else None
            except Exception:
                return None

        lower = model_path.lower()
        if lower.endswith(".onnx"):
            return _read_onnx_roi(model_path)

        if lower.endswith(".pt"):
            # sibling .onnx
            pt = Path(model_path)
            for cand in (pt.with_suffix(".onnx"),
                         pt.parent / "best.onnx",
                         pt.parent / "last.onnx"):
                if cand.is_file():
                    r = _read_onnx_roi(str(cand))
                    if r:
                        return r
            # checkpoint 내부 roi (tv_trainer 포맷)
            try:
                import torch
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    r = ckpt.get("roi")
                    if r and len(r) == 4:
                        return list(r)
            except Exception:
                pass
        return None

    def _on_gradcam_toggled(self, on: bool):
        self._gradcam_on = on
        if on:
            self._request_cam_for(self._current_img_path)
        else:
            self._redisplay_current()

    def _request_cam_for(self, img_path: str):
        """Grad-CAM 모드 켜진 상태에서 해당 이미지의 히트맵을 요청/적용."""
        if not img_path:
            return
        if img_path in self._cam_cache:
            self._redisplay_current()
            return
        if self._cam_thread is not None:
            # 이미 계산 중 — 최신 요청 경로만 저장해 둠
            self._cam_pending_path = img_path
            return

        pt_path = self._resolve_pt_for_gradcam()
        if not pt_path:
            # 해제 — 모델 없으면 모드 비활성
            self._btn_gradcam.blockSignals(True)
            self._btn_gradcam.setChecked(False)
            self._btn_gradcam.blockSignals(False)
            self._gradcam_on = False
            return

        roi = self._onnx_roi()
        self._busy_bar.show()
        worker = _GradCAMWorker(pt_path=pt_path, img_path=img_path, roi=roi)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result.connect(self._on_gradcam_result)
        worker.error.connect(self._on_error)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_gradcam_done)
        self._cam_worker = worker
        self._cam_thread = thread
        self._cam_pending_path = ""
        thread.start()

    def _on_gradcam_result(self, img_path: str, heatmap: np.ndarray,
                           overlay: np.ndarray, text: str):
        self._cam_cache[img_path] = heatmap
        if self._gradcam_on and img_path == self._current_img_path:
            self._redisplay_current()
        self._result_box.setPlainText(text)

    def _on_gradcam_done(self):
        self._cam_worker = None
        self._cam_thread = None
        self._busy_bar.hide()
        # 대기 중 요청이 있으면 바로 처리
        if self._gradcam_on and self._cam_pending_path:
            p, self._cam_pending_path = self._cam_pending_path, ""
            self._request_cam_for(p)

    def _blend_cam(self, img_bgr: np.ndarray, img_path: str) -> np.ndarray:
        """히트맵 캐시가 있으면 img 위에 블렌딩해 반환, 없으면 원본."""
        import cv2
        heatmap = self._cam_cache.get(img_path)
        if heatmap is None:
            return img_bgr
        h, w = img_bgr.shape[:2]
        if heatmap.shape[:2] != (h, w):
            heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        color = cv2.applyColorMap(
            (np.clip(heatmap, 0, 1) * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
        )
        return cv2.addWeighted(img_bgr, 0.6, color, 0.4, 0)

    def _display_image(self, img_path: str, img_bgr: np.ndarray):
        """이미지를 뷰에 표시. 모드 켜져 있고 히트맵 캐시 있으면 블렌딩."""
        self._current_img_path = img_path
        self._base_display_img = img_bgr
        if self._gradcam_on:
            img_bgr = self._blend_cam(img_bgr, img_path)
        self._img_view.set_cv2(img_bgr)

    def _redisplay_current(self):
        """현재 베이스 이미지를 다시 표시 (토글 on/off 시 블렌딩 갱신)."""
        if self._base_display_img is not None and self._current_img_path:
            self._display_image(self._current_img_path, self._base_display_img)

    def _overlay_classify_result(self, img_path: str, items: list):
        """분류 결과를 이미지 위에 오버레이 — 전체 클래스 확률 + OK/NG 판정"""
        import cv2
        raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or not items:
            return
        h, w = img.shape[:2]

        ok_cls = [c.strip() for c in self._dl_ok_cls.text().split(",") if c.strip()]
        top_cls, top_conf = items[0][0], items[0][1]
        is_ok = not ok_cls or top_cls in ok_cls
        verdict = "OK" if is_ok else "NG"

        # 반투명 배경 패널
        line_h = 36
        pad = 12
        panel_h = pad + line_h * (len(items) + 1) + pad
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

        # OK/NG 판정
        verdict_color = (0, 210, 90) if is_ok else (60, 60, 240)
        cv2.putText(img, verdict, (pad, pad + line_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, verdict_color, 3)
        cv2.putText(img, f"{top_cls}  {top_conf * 100:.1f}%",
                    (pad + 90, pad + line_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # 전체 클래스 확률 바
        y0 = pad + line_h + 8
        bar_max_w = min(w - pad * 2 - 160, 300)
        for rank, item in enumerate(items):
            cls_name, conf = item[0], item[1]
            y = y0 + rank * line_h
            cv2.putText(img, cls_name, (pad, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
            bar_x = pad + 120
            bar_w = int(conf * bar_max_w)
            bar_color = (0, 210, 90) if rank == 0 and is_ok else (80, 140, 255)
            cv2.rectangle(img, (bar_x, y + 6), (bar_x + bar_w, y + 22),
                          bar_color, -1)
            cv2.rectangle(img, (bar_x, y + 6), (bar_x + bar_max_w, y + 22),
                          (60, 60, 60), 1)
            cv2.putText(img, f"{conf * 100:.1f}%",
                        (bar_x + bar_max_w + 8, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        self._display_image(img_path, img)

    def _overlay_detect_result(self, img_path: str, items: list, ok_cls: list):
        """검출 결과를 이미지 위에 바운딩 박스로 오버레이"""
        import cv2
        raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or not items:
            return

        for cls_name, conf, source, x1, y1, x2, y2 in items:
            is_ok = not ok_cls or cls_name in ok_cls
            color = (0, 210, 90) if is_ok else (60, 60, 240)

            # 바운딩 박스
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # 라벨 배경 + 텍스트
            label = f"{cls_name} {conf * 100:.1f}%"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(img, (x1, y1 - th - baseline - 6),
                          (x1 + tw + 8, y1), color, -1)
            cv2.putText(img, label, (x1 + 4, y1 - baseline - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2)

        self._display_image(img_path, img)

    # ------------------------------------------------------------------ crop ROI
    def _on_crop_roi_toggled(self, on: bool):
        if on and not self._last_det_items:
            self._btn_crop_roi.blockSignals(True)
            self._btn_crop_roi.setChecked(False)
            self._btn_crop_roi.blockSignals(False)
            self._result_box.setPlainText(
                "먼저 검사를 실행해 검출 결과를 얻은 후 크롭 ROI를 지정하세요."
            )
            return
        self._img_view.set_crop_mode(on)

    def _on_crop_roi_selected(self, rx: int, ry: int, rw: int, rh: int):
        det_items = [it for it in self._last_det_items if it[2] == "detect"]
        if not det_items:
            self._result_box.setPlainText("크롭 ROI 설정 실패: 검출 결과가 없습니다.")
            return
        _, _, _, x1, y1, x2, y2 = det_items[0]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        crop_cx = rx + rw // 2
        crop_cy = ry + rh // 2
        dx = crop_cx - cx
        dy = crop_cy - cy
        crop_offset = [dx, dy, rw, rh]

        tool = self._tool_combo.currentData()
        if tool is None:
            self._result_box.setPlainText("크롭 ROI 설정 실패: 레시피 툴을 먼저 선택하세요.")
            return
        tool.crop_offset = crop_offset
        self._refresh_crop_offset_label(tool)

        self._btn_crop_roi.blockSignals(True)
        self._btn_crop_roi.setChecked(False)
        self._btn_crop_roi.blockSignals(False)
        self._img_view.set_crop_mode(False)

        self._result_box.setPlainText(
            f"크롭 ROI 설정 완료\n\n"
            f"  검출 중심: ({cx}, {cy})\n"
            f"  크롭 중심 오프셋: dx={dx}, dy={dy}\n"
            f"  크롭 크기: {rw}×{rh}px\n\n"
            f"  crop_offset = {crop_offset}\n\n"
            f"레시피를 저장하면 수집 모드에서 이 영역을 자동 크롭합니다."
        )

    def _refresh_crop_offset_label(self, tool) -> None:
        off = getattr(tool, "crop_offset", []) or []
        if len(off) == 4:
            dx, dy, w, h = off
            self._crop_offset_lbl.setText(f"크롭 ROI: dx={dx} dy={dy} {w}×{h}px")
        else:
            self._crop_offset_lbl.setText("")
