"""
app/ui/pages/setup_tool_library.py
설정 화면(SetupPage)의 '툴 라이브러리' 탭 — 재사용 가능한 검사 툴 프리셋 관리.

SetupToolLibraryMixin 으로 분리해 SetupPage 가 상속한다.
  · self._lib_* 위젯 속성은 모두 이 믹스인의 _build_lib_* 메서드 안에서 생성된다.
  · self._browse_model_to 등 일부 헬퍼는 SetupPage 본체에 정의되어 MRO 로 해석된다.
  · ToolLibraryRepository / InspectionTool 은 메서드 내부에서 지연 import 한다.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QFrame,
    QSplitter, QScrollArea, QStackedWidget, QMessageBox,
    QListWidget, QListWidgetItem,
)


class SetupToolLibraryMixin:
    """SetupPage 의 툴 라이브러리 탭 관련 메서드 모음 (믹스인)."""

    def _build_tool_library_panel(self) -> QWidget:
        """전역 툴 라이브러리: 검사 툴 템플릿을 생성·관리하는 전용 탭."""
        outer_w = QWidget()
        outer_lay = QVBoxLayout(outer_w)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        # ── 상단 제목 ──────────────────────────────
        title = QLabel("🔧  툴 라이브러리")
        title.setStyleSheet(
            "font-size:15px; font-weight:700; color:#aaa9fc;"
            " padding:10px 16px 6px 16px;"
        )
        outer_lay.addWidget(title)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(3)
        outer_lay.addWidget(splitter, stretch=1)

        # ── 좌측: 툴 목록 ─────────────────────────
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(10, 6, 6, 10)
        left_lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        lbl = QLabel("툴 목록")
        lbl.setStyleSheet("font-size:12px; font-weight:600; color:#aaa9fc;")
        hdr_row.addWidget(lbl, stretch=1)
        btn_lib_add = QPushButton("+ 추가")
        btn_lib_add.setFixedSize(60, 26)
        btn_lib_add.clicked.connect(self._lib_tool_add)
        btn_lib_del = QPushButton("− 삭제")
        btn_lib_del.setFixedSize(60, 26)
        btn_lib_del.clicked.connect(self._lib_tool_del)
        hdr_row.addWidget(btn_lib_add)
        hdr_row.addWidget(btn_lib_del)
        left_lay.addLayout(hdr_row)

        self._lib_tool_list = QListWidget()
        self._lib_tool_list.currentRowChanged.connect(self._lib_on_tool_row_changed)
        left_lay.addWidget(self._lib_tool_list, stretch=1)

        splitter.addWidget(left_w)

        # ── 우측: 툴 설정 폼 ─────────────────────
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)

        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(10, 8, 12, 8)
        right_lay.setSpacing(8)

        # 이름 / 엔진 / 사양키
        hdr_frame = QFrame()
        hdr_frame.setFrameShape(QFrame.StyledPanel)
        hdr_form = QFormLayout(hdr_frame)
        hdr_form.setContentsMargins(10, 8, 10, 8)
        hdr_form.setSpacing(6)

        self._lib_tool_name_edit = QLineEdit()
        self._lib_tool_engine = QComboBox()
        self._lib_tool_engine.addItem("딥러닝  (분류)",              "yolo")
        self._lib_tool_engine.addItem("바코드 인식",                 "barcode")
        self._lib_tool_engine.addItem("패턴 매칭",                  "pattern")
        self._lib_tool_engine.addItem("블롭 검출",                  "blob")
        self._lib_tool_engine.addItem("코그넥스 딥러닝  (vidi2)",   "cognex_dl")
        self._lib_tool_engine.addItem("OCR 문자 인식",              "ocr")
        self._lib_tool_engine.addItem("미사용  (검사 없음)",        "none")
        self._lib_tool_spec_key = QLineEdit()
        self._lib_tool_spec_key.setPlaceholderText("차종 사양 키  (예: alc_code)")

        hdr_form.addRow("이름:",      self._lib_tool_name_edit)
        hdr_form.addRow("검사 방식:", self._lib_tool_engine)
        hdr_form.addRow("사양 키:",   self._lib_tool_spec_key)
        right_lay.addWidget(hdr_frame)

        # 엔진별 파라미터 스택
        self._lib_engine_stack = QStackedWidget()
        self._lib_engine_stack.addWidget(self._build_lib_dl_params())       # 0
        self._lib_engine_stack.addWidget(self._build_lib_barcode_params())  # 1
        self._lib_engine_stack.addWidget(self._build_lib_pattern_params())  # 2
        self._lib_engine_stack.addWidget(self._build_lib_blob_params())     # 3
        self._lib_engine_stack.addWidget(self._build_lib_cognex_params())   # 4
        self._lib_engine_stack.addWidget(self._build_lib_ocr_params())      # 5
        self._lib_engine_stack.addWidget(self._build_lib_none_params())     # 6
        self._lib_tool_engine.currentIndexChanged.connect(
            self._lib_engine_stack.setCurrentIndex
        )
        right_lay.addWidget(self._lib_engine_stack)
        right_lay.addStretch()

        right_scroll.setWidget(right_w)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([200, 800])

        # ── 하단 버튼 ─────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(10, 6, 10, 8)
        btn_apply = QPushButton("저장")
        btn_apply.setFixedHeight(30)
        btn_apply.setMinimumWidth(80)
        btn_apply.setStyleSheet(
            "background:#2a3a7a; color:#aaa9fc; font-weight:600; padding:4px 14px;"
        )
        btn_apply.clicked.connect(self._lib_tool_apply)
        btn_row.addStretch()
        btn_row.addWidget(btn_apply)
        outer_lay.addLayout(btn_row)

        self._lib_refresh_list()
        return outer_w

    # ── 라이브러리 엔진 파라미터 위젯 ──────────────

    def _build_lib_dl_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_dl_model_edit = QLineEdit()
        self._lib_dl_model_edit.setPlaceholderText("모델 파일 경로 (.onnx)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(lambda: self._browse_model_to(self._lib_dl_model_edit))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(self._lib_dl_model_edit); ml.addWidget(btn)
        self._lib_dl_conf = QDoubleSpinBox()
        self._lib_dl_conf.setRange(0.01, 1.0); self._lib_dl_conf.setSingleStep(0.05)
        self._lib_dl_conf.setValue(0.6)
        self._lib_dl_iou = QDoubleSpinBox()
        self._lib_dl_iou.setRange(0.01, 1.0); self._lib_dl_iou.setSingleStep(0.05)
        self._lib_dl_iou.setValue(0.45)
        self._lib_dl_device = QComboBox()
        self._lib_dl_device.addItems(["auto", "cpu", "mps", "cuda"])
        self._lib_dl_ok_cls = QLineEdit()
        self._lib_dl_ok_cls.setPlaceholderText("OK 클래스 (쉼표 구분, 비우면 모두 OK)")
        f.addRow("모델 파일:", mw)
        f.addRow("신뢰도:",    self._lib_dl_conf)
        f.addRow("IOU:",       self._lib_dl_iou)
        f.addRow("디바이스:",  self._lib_dl_device)
        f.addRow("OK 클래스:", self._lib_dl_ok_cls)
        return w

    def _build_lib_barcode_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_bc_patterns = QLineEdit()
        self._lib_bc_patterns.setPlaceholderText("^KIA,\\d{13}  (정규식, 비우면 모두 허용)")
        f.addRow("허용 패턴:", self._lib_bc_patterns)
        return w

    def _build_lib_pattern_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_pat_model_edit = QLineEdit()
        self._lib_pat_model_edit.setPlaceholderText("템플릿 이미지 경로 (.png / .jpg)")
        btn = QPushButton("찾기"); btn.setFixedWidth(46)
        btn.clicked.connect(lambda: self._browse_model_to(
            self._lib_pat_model_edit, "이미지 파일 (*.png *.jpg *.jpeg *.bmp)"
        ))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(self._lib_pat_model_edit); ml.addWidget(btn)
        self._lib_pat_conf = QDoubleSpinBox()
        self._lib_pat_conf.setRange(0.01, 1.0); self._lib_pat_conf.setSingleStep(0.05)
        self._lib_pat_conf.setValue(0.8)
        f.addRow("템플릿:",      mw)
        f.addRow("일치 임계값:", self._lib_pat_conf)
        return w

    def _build_lib_blob_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_blob_lo  = QSpinBox(); self._lib_blob_lo.setRange(0, 255)
        self._lib_blob_hi  = QSpinBox(); self._lib_blob_hi.setRange(0, 255)
        self._lib_blob_hi.setValue(255)
        self._lib_blob_min = QSpinBox(); self._lib_blob_min.setRange(0, 10_000_000)
        self._lib_blob_max = QSpinBox(); self._lib_blob_max.setRange(0, 10_000_000)
        self._lib_blob_max.setValue(1_000_000)
        f.addRow("밝기 하한 (lo):", self._lib_blob_lo)
        f.addRow("밝기 상한 (hi):", self._lib_blob_hi)
        f.addRow("최소 픽셀 수:",   self._lib_blob_min)
        f.addRow("최대 픽셀 수:",   self._lib_blob_max)
        return w

    def _build_lib_cognex_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_cdl_model_edit = QLineEdit()
        self._lib_cdl_model_edit.setPlaceholderText("ViDi 런타임 데이터베이스 경로")
        btn = QPushButton("…"); btn.setFixedWidth(28)
        btn.clicked.connect(lambda: self._browse_model_to(
            self._lib_cdl_model_edit, "ViDi 런타임 DB (*.vidb);;모든 파일 (*)"
        ))
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(self._lib_cdl_model_edit); ml.addWidget(btn)
        self._lib_cdl_conf = QDoubleSpinBox()
        self._lib_cdl_conf.setRange(0.0, 1.0); self._lib_cdl_conf.setSingleStep(0.05)
        self._lib_cdl_conf.setValue(0.5)
        self._lib_cdl_stream = QLineEdit(); self._lib_cdl_stream.setPlaceholderText("Stream1")
        self._lib_cdl_tool   = QLineEdit(); self._lib_cdl_tool.setPlaceholderText("(비우면 전체 실행)")
        self._lib_cdl_ok_cls = QLineEdit(); self._lib_cdl_ok_cls.setPlaceholderText("OK, PASS")
        f.addRow("런타임 DB:", mw)
        f.addRow("임계값:",    self._lib_cdl_conf)
        f.addRow("스트림:",    self._lib_cdl_stream)
        f.addRow("툴 이름:",   self._lib_cdl_tool)
        f.addRow("OK 클래스:", self._lib_cdl_ok_cls)
        return w

    def _build_lib_ocr_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(w); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)
        self._lib_ocr_engine_cmb = QComboBox()
        self._lib_ocr_engine_cmb.addItem("EasyOCR  (권장·빠름)", "easyocr")
        self._lib_ocr_engine_cmb.addItem("PaddleOCR  (경량)", "paddleocr")
        self._lib_ocr_engine_cmb.addItem("Qwen3-VL  (최고 정확도)", "qwen3vl")
        self._lib_ocr_lang_edit = QLineEdit()
        self._lib_ocr_lang_edit.setPlaceholderText("korean / en")
        self._lib_ocr_pattern_edit = QLineEdit()
        self._lib_ocr_pattern_edit.setPlaceholderText("정규식 패턴 (비우면 전체 허용)")
        self._lib_ocr_model_id_edit = QLineEdit()
        self._lib_ocr_model_id_edit.setPlaceholderText("/path/to/Qwen3-VL-8B-Instruct")
        self._lib_ocr_quantize_chk = QCheckBox("8-bit 양자화")
        self._lib_ocr_model_lbl = QLabel("모델 경로:")
        self._lib_ocr_quantize_lbl = QLabel("")
        f.addRow("OCR 엔진:",    self._lib_ocr_engine_cmb)
        f.addRow("언어:",        self._lib_ocr_lang_edit)
        f.addRow("텍스트 패턴:", self._lib_ocr_pattern_edit)
        f.addRow(self._lib_ocr_model_lbl,    self._lib_ocr_model_id_edit)
        f.addRow(self._lib_ocr_quantize_lbl, self._lib_ocr_quantize_chk)

        def _toggle(idx):
            is_q = self._lib_ocr_engine_cmb.currentData() == "qwen3vl"
            self._lib_ocr_model_id_edit.setVisible(is_q)
            self._lib_ocr_model_lbl.setVisible(is_q)
            self._lib_ocr_quantize_chk.setVisible(is_q)
            self._lib_ocr_quantize_lbl.setVisible(is_q)
            self._lib_ocr_lang_edit.setEnabled(not is_q)
        self._lib_ocr_engine_cmb.currentIndexChanged.connect(_toggle)
        _toggle(0)
        return w

    def _build_lib_none_params(self) -> QWidget:
        w = QFrame(); w.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(w); lay.setContentsMargins(10, 12, 10, 12)
        lbl = QLabel("이 툴에서는 검사를 수행하지 않습니다.")
        lbl.setStyleSheet("color:#555; font-size:12px;")
        lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(lbl)
        return w

    # ── 라이브러리 CRUD ────────────────────────────

    def _lib_refresh_list(self):
        from app.core.tool_library import ToolLibraryRepository
        self._lib_tool_list.blockSignals(True)
        self._lib_tool_list.clear()
        for t in ToolLibraryRepository.instance().all():
            item = QListWidgetItem(f"{t.name}  [{t.engine}]")
            item.setData(Qt.UserRole, t.id)
            self._lib_tool_list.addItem(item)
        self._lib_tool_list.blockSignals(False)

    def _lib_tool_add(self):
        from app.core.recipe import InspectionTool
        from app.core.tool_library import ToolLibraryRepository
        n = self._lib_tool_list.count() + 1
        tool = ToolLibraryRepository.instance().add(
            InspectionTool(name=f"새 툴 {n}", engine="yolo")
        )
        self._lib_refresh_list()
        for i in range(self._lib_tool_list.count()):
            if self._lib_tool_list.item(i).data(Qt.UserRole) == tool.id:
                self._lib_tool_list.setCurrentRow(i)
                break

    def _lib_tool_del(self):
        from app.core.tool_library import ToolLibraryRepository
        item = self._lib_tool_list.currentItem()
        if not item:
            return
        tool_id = item.data(Qt.UserRole)
        ToolLibraryRepository.instance().delete(tool_id)
        self._lib_refresh_list()

    def _lib_tool_apply(self):
        from app.core.tool_library import ToolLibraryRepository
        item = self._lib_tool_list.currentItem()
        if not item:
            return
        tool_id = item.data(Qt.UserRole)
        repo = ToolLibraryRepository.instance()
        tool = repo.get(tool_id)
        if not tool:
            return

        tool.name    = self._lib_tool_name_edit.text().strip() or tool.name
        tool.engine  = self._lib_tool_engine.currentData() or "yolo"
        tool.spec_key = self._lib_tool_spec_key.text().strip()

        if tool.engine == "yolo":
            tool.model_path           = self._lib_dl_model_edit.text().strip()
            tool.confidence_threshold = self._lib_dl_conf.value()
            tool.iou_threshold        = self._lib_dl_iou.value()
            tool.device               = self._lib_dl_device.currentText()
            tool.ok_classes           = [c.strip() for c in
                                         self._lib_dl_ok_cls.text().split(",") if c.strip()]
        elif tool.engine == "barcode":
            tool.ok_classes = [c.strip() for c in
                                self._lib_bc_patterns.text().split(",") if c.strip()]
        elif tool.engine == "pattern":
            tool.model_path           = self._lib_pat_model_edit.text().strip()
            tool.confidence_threshold = self._lib_pat_conf.value()
        elif tool.engine == "blob":
            tool.ok_classes = [
                f"lo={self._lib_blob_lo.value()}",
                f"hi={self._lib_blob_hi.value()}",
                f"min={self._lib_blob_min.value()}",
                f"max={self._lib_blob_max.value()}",
            ]
        elif tool.engine == "cognex_dl":
            tool.model_path           = self._lib_cdl_model_edit.text().strip()
            tool.confidence_threshold = self._lib_cdl_conf.value()
            stream_val = self._lib_cdl_stream.text().strip() or "Stream1"
            tool_val   = self._lib_cdl_tool.text().strip()
            ok_cls     = [c.strip() for c in
                          self._lib_cdl_ok_cls.text().split(",") if c.strip()]
            tool.ok_classes = [f"stream={stream_val}"]
            if tool_val:
                tool.ok_classes.append(f"tool={tool_val}")
            tool.ok_classes.extend(ok_cls)
        elif tool.engine == "ocr":
            engine_val  = self._lib_ocr_engine_cmb.currentData() or "easyocr"
            lang_val    = self._lib_ocr_lang_edit.text().strip() or "korean"
            pattern_val = self._lib_ocr_pattern_edit.text().strip()
            model_id    = self._lib_ocr_model_id_edit.text().strip()
            quantize    = self._lib_ocr_quantize_chk.isChecked()
            tool.ok_classes = [f"engine={engine_val}", f"lang={lang_val}"]
            if pattern_val:
                tool.ok_classes.append(f"pattern={pattern_val}")
            if engine_val == "qwen3vl" and model_id:
                tool.ok_classes.append(f"model_id={model_id}")
            if quantize:
                tool.ok_classes.append("quantize=1")

        repo.update(tool)
        # 목록 표시명 갱신
        item.setText(f"{tool.name}  [{tool.engine}]")
        QMessageBox.information(self, "저장", f"'{tool.name}' 이(가) 라이브러리에 저장되었습니다.")

    def _lib_on_tool_row_changed(self, row: int):
        from app.core.tool_library import ToolLibraryRepository
        item = self._lib_tool_list.item(row)
        if not item:
            return
        tool = ToolLibraryRepository.instance().get(item.data(Qt.UserRole))
        if not tool:
            return
        self._lib_load_tool_to_form(tool)

    def _lib_load_tool_to_form(self, tool):
        """라이브러리 툴 → 폼 위젯에 채우기."""
        self._lib_tool_name_edit.setText(tool.name)
        self._lib_tool_spec_key.setText(tool.spec_key)

        engine_map = {
            "yolo": 0, "barcode": 1, "pattern": 2,
            "blob": 3, "cognex_dl": 4, "ocr": 5, "none": 6,
        }
        self._lib_tool_engine.setCurrentIndex(engine_map.get(tool.engine, 0))

        kv = {item.split("=")[0].strip(): item.split("=", 1)[1].strip()
              for item in tool.ok_classes if "=" in item}

        if tool.engine == "yolo":
            self._lib_dl_model_edit.setText(tool.model_path)
            self._lib_dl_conf.setValue(tool.confidence_threshold)
            self._lib_dl_iou.setValue(tool.iou_threshold)
            idx = self._lib_dl_device.findText(tool.device)
            self._lib_dl_device.setCurrentIndex(max(0, idx))
            plain_cls = [c for c in tool.ok_classes if "=" not in c]
            self._lib_dl_ok_cls.setText(", ".join(plain_cls))
        elif tool.engine == "barcode":
            self._lib_bc_patterns.setText(", ".join(tool.ok_classes))
        elif tool.engine == "pattern":
            self._lib_pat_model_edit.setText(tool.model_path)
            self._lib_pat_conf.setValue(tool.confidence_threshold)
        elif tool.engine == "blob":
            self._lib_blob_lo.setValue(int(kv.get("lo", 0)))
            self._lib_blob_hi.setValue(int(kv.get("hi", 255)))
            self._lib_blob_min.setValue(int(kv.get("min", 0)))
            self._lib_blob_max.setValue(int(kv.get("max", 1_000_000)))
        elif tool.engine == "cognex_dl":
            self._lib_cdl_model_edit.setText(tool.model_path)
            self._lib_cdl_conf.setValue(tool.confidence_threshold)
            self._lib_cdl_stream.setText(kv.get("stream", "Stream1"))
            self._lib_cdl_tool.setText(kv.get("tool", ""))
            ok_cls = [c for c in tool.ok_classes
                      if not c.startswith("stream=") and not c.startswith("tool=")]
            self._lib_cdl_ok_cls.setText(", ".join(ok_cls))
        elif tool.engine == "ocr":
            engine_val = kv.get("engine", "easyocr")
            idx = self._lib_ocr_engine_cmb.findData(engine_val)
            self._lib_ocr_engine_cmb.setCurrentIndex(max(0, idx))
            self._lib_ocr_lang_edit.setText(kv.get("lang", "korean"))
            self._lib_ocr_pattern_edit.setText(kv.get("pattern", ""))
            self._lib_ocr_model_id_edit.setText(kv.get("model_id", ""))
            self._lib_ocr_quantize_chk.setChecked(kv.get("quantize", "0") == "1")
