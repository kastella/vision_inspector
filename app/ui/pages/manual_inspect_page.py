"""
app/ui/pages/manual_inspect_page.py
수동 검사 탭 — 폴더 열기 → 이미지 리스트 → 선택/전체 검사
엔진: 딥러닝(YOLO) | 바코드 | 블롭 | 패턴 | 레시피 툴에서 불러오기
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtGui import QPixmap, QImage, QFont, QBrush, QColor
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QDoubleSpinBox, QSpinBox,
    QGroupBox, QSplitter, QFileDialog, QTextEdit,
    QProgressBar, QSizePolicy, QListWidget, QListWidgetItem,
    QAbstractItemView, QMessageBox, QStackedWidget, QCheckBox,
)

logger = logging.getLogger(__name__)

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_MARK_NONE = "  "
_MARK_OK   = "✓ "
_MARK_NG   = "✗ "

_COLOR_OK   = QColor("#4caf50")
_COLOR_NG   = QColor("#f44336")
_COLOR_NONE = QColor("#c9d1d9")


# ── YOLO 추론 워커 ────────────────────────────────
class _YoloWorker(QObject):
    result_classify = Signal(str, list)         # img_path, [(class_name, conf), ...]
    result_detect   = Signal(str, object, list) # img_path, image_np, [(cls,conf,x1,y1,x2,y2)]
    error           = Signal(str)
    finished        = Signal()

    def __init__(self, model_path: str, img_path: str,
                 task: str, conf_thr: float, device: str,
                 ok_classes: list[str]):
        super().__init__()
        self.model_path = model_path
        self.img_path   = img_path
        self.task       = task
        self.conf_thr   = conf_thr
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

            dev = self.device if self.device != "auto" else None

            if self.task == "classify":
                res   = model.predict(img, imgsz=224, device=dev, verbose=False)[0]
                names = res.names
                probs = res.probs.data.cpu().numpy()
                top5  = probs.argsort()[::-1][:5]
                items = [(names[i], float(probs[i])) for i in top5
                         if float(probs[i]) >= self.conf_thr]
                self.result_classify.emit(self.img_path, items)
            else:
                res = model.predict(img, conf=self.conf_thr,
                                    device=dev, verbose=False)[0]
                dets = []
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    dets.append((
                        res.names[cls_id],
                        float(box.conf[0]),
                        *[int(v) for v in box.xyxy[0]],
                    ))
                self.result_detect.emit(self.img_path, img, dets)

        except Exception as e:
            logger.exception(e)
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ── 어댑터 기반 워커 (YOLO 외 엔진) ────────────────
class _AdapterWorker(QObject):
    """barcode / blob / pattern / caliper 등 어댑터 엔진용 워커."""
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


# ── 이미지 뷰어 ──────────────────────────────────
class _ImageView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            "background:#0d1117; border:1px solid #333;"
            "color:#555; font-size:14px;"
        )
        self.setText("이미지 없음")
        self.setFont(QFont("Arial", 12))
        self._pix: QPixmap | None = None

    def set_cv2(self, img: np.ndarray):
        h, w = img.shape[:2]
        rgb  = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self._pix = QPixmap.fromImage(qimg)
        self._fit()

    def set_path(self, path: str):
        self._pix = QPixmap(path)
        if self._pix.isNull():
            import cv2
            raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None:
                self.set_cv2(img)
            return
        self._fit()

    def _fit(self):
        if self._pix and not self._pix.isNull():
            super().setPixmap(
                self._pix.scaled(self.size(), Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation)
            )

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)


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
            return
        self._load_tool(tool)

    def _load_tool(self, tool):
        """레시피 툴 설정을 UI에 반영."""
        # 엔진 콤보 전환
        engine = getattr(tool, "engine", "yolo")
        ei = self._engine_combo.findData(engine)
        if ei >= 0:
            self._engine_combo.setCurrentIndex(ei)

        kv = self._parse_kv(tool.ok_classes)

        if engine == "yolo":
            self._yolo_model.setText(getattr(tool, "model_path", ""))
            self._yolo_conf.setValue(tool.confidence_threshold)
            self._yolo_device.setCurrentText(tool.device)
            self._yolo_ok_cls.setText(", ".join(tool.ok_classes))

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
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([420, 900])
        root.addWidget(splitter)

    # ── 왼쪽 패널 ────────────────────────────────
    def _build_left(self) -> QWidget:
        w = QWidget()
        w.setMaximumWidth(460)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # ── 검사 설정 그룹 ────────────────────────
        grp_cfg = QGroupBox("검사 설정")
        cfg_lay = QVBoxLayout(grp_cfg)
        cfg_lay.setSpacing(6)

        # 레시피 툴 불러오기
        tool_row = QHBoxLayout()
        tool_row.addWidget(QLabel("레시피 툴:"))
        self._tool_combo = QComboBox()
        self._tool_combo.addItem("(툴 선택 안 함)", None)
        self._tool_combo.currentIndexChanged.connect(self._on_tool_selected)
        tool_row.addWidget(self._tool_combo, stretch=1)
        cfg_lay.addLayout(tool_row)

        # 엔진 선택
        engine_row = QHBoxLayout()
        engine_row.addWidget(QLabel("검사 방식:"))
        self._engine_combo = QComboBox()
        self._engine_combo.addItem("딥러닝  (YOLO)", "yolo")
        self._engine_combo.addItem("바코드 인식",     "barcode")
        self._engine_combo.addItem("블롭 검출",       "blob")
        self._engine_combo.addItem("패턴 매칭",       "pattern")
        self._engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        engine_row.addWidget(self._engine_combo, stretch=1)
        cfg_lay.addLayout(engine_row)

        # 엔진별 파라미터 스택 (0=yolo 1=barcode 2=blob 3=pattern)
        self._param_stack = QStackedWidget()
        self._param_stack.addWidget(self._build_yolo_params())
        self._param_stack.addWidget(self._build_barcode_params())
        self._param_stack.addWidget(self._build_blob_params())
        self._param_stack.addWidget(self._build_pattern_params())
        self._engine_combo.currentIndexChanged.connect(
            self._param_stack.setCurrentIndex
        )
        cfg_lay.addWidget(self._param_stack)
        lay.addWidget(grp_cfg)

        # ── 이미지 목록 ───────────────────────────
        grp_list = QGroupBox("이미지 목록")
        list_lay  = QVBoxLayout(grp_list)
        list_lay.setSpacing(6)

        folder_row = QHBoxLayout()
        self._folder_edit = QLineEdit()
        self._folder_edit.setPlaceholderText("폴더 경로")
        self._folder_edit.setReadOnly(True)
        btn_folder = QPushButton("폴더 열기")
        btn_folder.setFixedWidth(80)
        btn_folder.clicked.connect(self._open_folder)
        folder_row.addWidget(self._folder_edit)
        folder_row.addWidget(btn_folder)
        list_lay.addLayout(folder_row)

        self._img_list = QListWidget()
        self._img_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._img_list.setStyleSheet(
            "QListWidget{border:1px solid #333; border-radius:4px; background:#0d1117;}"
            "QListWidget::item{padding:5px 8px; font-size:12px; font-family:'Courier New';}"
            "QListWidget::item:selected{background:#1a2a4a; color:#aaa9fc;}"
        )
        self._img_list.currentRowChanged.connect(self._on_list_row_changed)
        list_lay.addWidget(self._img_list, stretch=1)

        self._summary_lbl = QLabel("이미지 없음")
        self._summary_lbl.setStyleSheet("color:#888; font-size:11px;")
        list_lay.addWidget(self._summary_lbl)

        lay.addWidget(grp_list, stretch=1)

        # ── 실행 버튼 ─────────────────────────────
        self._btn_run = QPushButton("▶  선택 검사")
        self._btn_run.setFixedHeight(38)
        self._btn_run.setStyleSheet(
            "background:#2a5298; color:white; font-weight:bold; border-radius:6px;"
        )
        self._btn_run.clicked.connect(self._run_selected)
        lay.addWidget(self._btn_run)

        self._btn_all = QPushButton("⏩  전체 검사")
        self._btn_all.setFixedHeight(34)
        self._btn_all.setStyleSheet(
            "background:#1e4a2a; color:white; font-weight:bold; border-radius:6px;"
        )
        self._btn_all.clicked.connect(self._run_all)
        lay.addWidget(self._btn_all)

        self._btn_abort = QPushButton("■  중단")
        self._btn_abort.setFixedHeight(30)
        self._btn_abort.setEnabled(False)
        self._btn_abort.clicked.connect(self._abort_batch)
        lay.addWidget(self._btn_abort)

        self._busy_bar = QProgressBar()
        self._busy_bar.setRange(0, 0)
        self._busy_bar.setFixedHeight(5)
        self._busy_bar.setTextVisible(False)
        self._busy_bar.setStyleSheet(
            "QProgressBar{border:none; background:#161b22;}"
            "QProgressBar::chunk{background:#2a5298;}"
        )
        self._busy_bar.hide()
        lay.addWidget(self._busy_bar)

        return w

    # ── 엔진별 파라미터 위젯 ─────────────────────
    def _build_yolo_params(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w); f.setContentsMargins(0, 4, 0, 4); f.setSpacing(5)

        self._yolo_model = QLineEdit()
        self._yolo_model.setPlaceholderText("모델 파일 (.onnx / .pt)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(self._browse_yolo_model)
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0,0,0,0)
        ml.addWidget(self._yolo_model); ml.addWidget(btn)

        self._yolo_task = QComboBox()
        self._yolo_task.addItems(["classify  (분류)", "detect  (감지)"])
        self._yolo_device = QComboBox()
        self._yolo_device.addItems(["auto", "cpu", "mps", "cuda"])
        self._yolo_conf = QDoubleSpinBox()
        self._yolo_conf.setRange(0.01, 1.0); self._yolo_conf.setSingleStep(0.05)
        self._yolo_conf.setValue(0.25)
        self._yolo_ok_cls = QLineEdit()
        self._yolo_ok_cls.setPlaceholderText("OK 클래스 (쉼표 구분, 비우면 모두 OK)")

        f.addRow("모델 파일:", mw)
        f.addRow("태스크:",   self._yolo_task)
        f.addRow("디바이스:", self._yolo_device)
        f.addRow("신뢰도:",   self._yolo_conf)
        f.addRow("OK 클래스:", self._yolo_ok_cls)
        return w

    def _build_barcode_params(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w); f.setContentsMargins(0, 4, 0, 4); f.setSpacing(5)

        self._bc_patterns = QLineEdit()
        self._bc_patterns.setPlaceholderText("^KIA,\\d{13}  (정규식, 비우면 모두 허용)")
        hint = QLabel("쉼표로 구분된 정규식 중 하나 매칭 시 OK")
        hint.setStyleSheet("font-size:11px; color:#666;")

        f.addRow("허용 패턴:", self._bc_patterns)
        f.addRow("", hint)
        return w

    def _build_blob_params(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w); f.setContentsMargins(0, 4, 0, 4); f.setSpacing(5)

        self._blob_lo = QSpinBox(); self._blob_lo.setRange(0, 255)
        self._blob_hi = QSpinBox(); self._blob_hi.setRange(0, 255); self._blob_hi.setValue(255)
        self._blob_min = QSpinBox(); self._blob_min.setRange(0, 10_000_000)
        self._blob_max = QSpinBox(); self._blob_max.setRange(0, 10_000_000)
        self._blob_max.setValue(1_000_000)
        self._blob_roi_edit = QLineEdit()
        self._blob_roi_edit.setPlaceholderText("x1,y1,x2,y2  (비우면 전체 이미지)")

        f.addRow("밝기 하한 (lo):", self._blob_lo)
        f.addRow("밝기 상한 (hi):", self._blob_hi)
        f.addRow("최소 픽셀 수:",   self._blob_min)
        f.addRow("최대 픽셀 수:",   self._blob_max)
        f.addRow("ROI:",            self._blob_roi_edit)
        return w

    def _build_pattern_params(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w); f.setContentsMargins(0, 4, 0, 4); f.setSpacing(5)

        self._pat_template = QLineEdit()
        self._pat_template.setPlaceholderText("템플릿 이미지 (.png / .jpg)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(lambda: self._browse_file(
            self._pat_template, "이미지 파일 (*.png *.jpg *.jpeg *.bmp)"
        ))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0,0,0,0)
        ml.addWidget(self._pat_template); ml.addWidget(btn)

        self._pat_conf = QDoubleSpinBox()
        self._pat_conf.setRange(0.01, 1.0); self._pat_conf.setSingleStep(0.05)
        self._pat_conf.setValue(0.8)
        self._pat_roi_edit = QLineEdit()
        self._pat_roi_edit.setPlaceholderText("x1,y1,x2,y2  (비우면 전체 이미지)")

        f.addRow("템플릿:", mw)
        f.addRow("일치 임계값:", self._pat_conf)
        f.addRow("ROI:", self._pat_roi_edit)
        return w

    def _on_engine_changed(self, idx: int):
        self._param_stack.setCurrentIndex(idx)

    # ── 오른쪽 패널 ──────────────────────────────
    def _build_right(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        img_grp = QGroupBox("이미지")
        img_lay = QVBoxLayout(img_grp)
        self._img_view = _ImageView()
        img_lay.addWidget(self._img_view)
        lay.addWidget(img_grp, stretch=3)

        res_grp = QGroupBox("추론 결과")
        res_lay = QVBoxLayout(res_grp)
        self._result_box = QTextEdit()
        self._result_box.setReadOnly(True)
        self._result_box.setFont(QFont("Courier New", 13))
        self._result_box.setStyleSheet(
            "background:#0d1117; color:#c9d1d9; border:none;"
        )
        res_lay.addWidget(self._result_box)
        lay.addWidget(res_grp, stretch=1)

        return w

    # ── 파일 선택 유틸 ────────────────────────────
    def _browse_yolo_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "모델 파일 선택", "",
            "모델 파일 (*.onnx *.pt);;ONNX (*.onnx);;PyTorch (*.pt)"
        )
        if path:
            self._yolo_model.setText(path)
            stem = Path(path).stem.lower()
            self._yolo_task.setCurrentIndex(
                0 if ("-cls" in stem or "cls" in stem) else 1
            )

    def _browse_file(self, target: QLineEdit, filt: str):
        path, _ = QFileDialog.getOpenFileName(self, "파일 선택", "", filt)
        if path:
            target.setText(path)

    # ── 폴더 열기 ─────────────────────────────────
    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택")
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
        if path:
            self._img_view.set_path(path)
            if path in self._results:
                verdict, cls_name, conf = self._results[path]
                self._show_cached_result(verdict, cls_name, conf)
            else:
                self._result_box.clear()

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
        if engine == "yolo" and not self._yolo_model.text().strip():
            QMessageBox.warning(self, "경고", "YOLO 모델 파일을 먼저 지정하세요.")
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

    # ── 단일 추론 실행 ────────────────────────────
    def _run_inference(self, img_path: str):
        engine = self._engine_combo.currentData()
        self._result_box.setPlainText(f"추론 중…\n{Path(img_path).name}")

        if engine == "yolo":
            task    = "classify" if self._yolo_task.currentIndex() == 0 else "detect"
            ok_cls  = [c.strip() for c in self._yolo_ok_cls.text().split(",") if c.strip()]
            worker  = _YoloWorker(
                model_path=self._yolo_model.text().strip(),
                img_path=img_path,
                task=task,
                conf_thr=self._yolo_conf.value(),
                device=self._yolo_device.currentText(),
                ok_classes=ok_cls,
            )
            thread = QThread()
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.result_classify.connect(self._on_classify)
            worker.result_detect.connect(self._on_detect)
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
    def _on_classify(self, img_path: str, items: list):
        if not items:
            self._result_box.setPlainText("결과 없음 (신뢰도 임계값 이하)")
            self._set_item_result(img_path, "NG", "—", 0.0)
            return

        bar_width = 28
        lines = [f"[분류]  {Path(img_path).name}\n"]
        for rank, (cls_name, conf) in enumerate(items, 1):
            filled = int(conf * bar_width)
            bar    = "█" * filled + "░" * (bar_width - filled)
            lines.append(f"  {rank}.  {cls_name:<20s}  {bar}  {conf*100:.1f}%")

        self._result_box.setPlainText("\n".join(lines))

        top_cls, top_conf = items[0]
        # OK 클래스 필터 적용
        ok_cls = [c.strip() for c in self._yolo_ok_cls.text().split(",") if c.strip()]
        verdict = "OK" if (not ok_cls or top_cls in ok_cls) else "NG"
        self._set_item_result(img_path, verdict, top_cls, top_conf)
        self._overlay_classify_label(img_path, top_cls, top_conf)

    def _on_detect(self, img_path: str, img: np.ndarray, dets: list):
        import cv2
        ok_cls  = [c.strip() for c in self._yolo_ok_cls.text().split(",") if c.strip()]
        overlay = img.copy()
        lines   = [f"[감지]  {Path(img_path).name}  —  {len(dets)}개\n"]
        for cls_name, conf, x1, y1, x2, y2 in dets:
            is_ok = not ok_cls or cls_name in ok_cls
            color = (0, 200, 80) if is_ok else (60, 60, 220)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(overlay, f"{cls_name} {conf:.2f}",
                        (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            lines.append(f"  {cls_name:<20s}  conf={conf:.3f}  "
                         f"bbox=({x1},{y1})-({x2},{y2})")
        self._img_view.set_cv2(overlay)
        self._result_box.setPlainText("\n".join(lines))

        verdict  = "OK" if (dets and (not ok_cls or dets[0][0] in ok_cls)) else "NG"
        top_cls  = dets[0][0] if dets else "—"
        top_conf = dets[0][1] if dets else 0.0
        self._set_item_result(img_path, verdict, top_cls, top_conf)

    def _on_adapter_result(self, img_path: str, overlay: np.ndarray,
                           dets: list, verdict: str):
        self._img_view.set_cv2(overlay)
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
            f"[캐시됨]\n\n  판정:  {verdict}\n  클래스: {cls_name}\n  신뢰도: {conf*100:.1f}%"
        )

    def _update_summary(self):
        total = self._img_list.count()
        ok    = sum(1 for v in self._results.values() if v[0] == "OK")
        ng    = sum(1 for v in self._results.values() if v[0] == "NG")
        done  = len(self._results)
        self._summary_lbl.setText(
            f"총 {total}장  |  검사완료 {done}  |  OK {ok}  NG {ng}  미검사 {total - done}"
        )

    def _overlay_classify_label(self, img_path: str, cls_name: str, conf: float):
        import cv2
        raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            return
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.putText(img, f"{cls_name}  {conf*100:.1f}%",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 210, 90), 2)
        self._img_view.set_cv2(img)
