"""
app/ui/pages/inspection_page.py
메인 검사 화면 — 라이브 뷰 + 측정값 패널
"""
from __future__ import annotations
import logging
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
    QLabel, QFrame, QSizePolicy, QScrollArea,
    QTextEdit, QPushButton, QSplitter,
)
from PySide6.QtCore import Qt, Signal, QObject, QPoint, QEvent
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QFont, QPen
import numpy as np

from app.core.inspection_result import InspectionFrame, JudgeResult
from app.core.pipeline import InspectionPipeline


class CameraView(QWidget):
    """
    단일 카메라 라이브 뷰 — 줌/팬/핀치 인터랙티브 뷰어.
    · 스크롤 휠 / 두 손가락 스크롤: 커서 위치 기준 줌
    · 핀치 (macOS 트랙패드): ZoomNativeGesture
    · 좌클릭 드래그: 패닝
    · 더블클릭: 줌·패닝 리셋
    """
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_AcceptTouchEvents, True)

        self._label_text = label
        self._pixmap_orig: QPixmap | None = None
        self._orig_w = 1
        self._orig_h = 1
        self._scale  = 1.0
        self._offset = QPoint(0, 0)

        self._zoom: float  = 1.0
        self._pan:  QPoint = QPoint(0, 0)
        self._pan_start: QPoint | None = None
        self._pan_base:  QPoint = QPoint(0, 0)

    def update_image(self, image: np.ndarray):
        if image is None:
            self._pixmap_orig = None
            self.update()
            return
        h, w = image.shape[:2]
        if len(image.shape) == 2:
            qimg = QImage(image.data, w, h, w, QImage.Format_Grayscale8)
        else:
            rgb = image[:, :, ::-1].copy()
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self._pixmap_orig = QPixmap.fromImage(qimg)
        self._orig_w, self._orig_h = w, h
        self.update()   # paintEvent 트리거

    # ── 마우스 이벤트 ────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._pixmap_orig:
            self._pan_start = e.position().toPoint()
            self._pan_base  = QPoint(self._pan)
            self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._pan_start and e.buttons() & Qt.LeftButton and self._pixmap_orig:
            self.setCursor(Qt.ClosedHandCursor)
            self._pan = self._pan_base + (e.position().toPoint() - self._pan_start)
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._zoom = 1.0
            self._pan  = QPoint(0, 0)
            self.update()

    def wheelEvent(self, e):
        if not self._pixmap_orig:
            return
        delta = e.angleDelta().y()
        if delta == 0:
            return
        self._apply_zoom(1.15 if delta > 0 else 1 / 1.15,
                         e.position().toPoint())
        e.accept()

    def event(self, e):
        """핀치 제스처 (macOS 트랙패드)"""
        if e.type() == QEvent.Type.NativeGesture:
            try:
                from PySide6.QtCore import Qt as _Qt
                if e.gestureType() == _Qt.NativeGestureType.ZoomNativeGesture:
                    self._apply_zoom(1.0 + e.value(), e.position().toPoint())
                    return True
            except Exception:
                pass
        return super().event(e)

    def _apply_zoom(self, factor: float, pos: QPoint):
        if not self._pixmap_orig:
            return
        new_zoom = max(0.1, min(30.0, self._zoom * factor))
        img_x = (pos.x() - self._offset.x()) / max(self._scale, 1e-6)
        img_y = (pos.y() - self._offset.y()) / max(self._scale, 1e-6)
        fw = self.width()  / self._orig_w if self._orig_w > 0 else 1.0
        fh = self.height() / self._orig_h if self._orig_h > 0 else 1.0
        ns  = min(fw, fh) * new_zoom
        nsw = max(1, int(self._orig_w * ns))
        nsh = max(1, int(self._orig_h * ns))
        self._pan = QPoint(
            pos.x() - int(img_x * ns) - (self.width()  - nsw) // 2,
            pos.y() - int(img_y * ns) - (self.height() - nsh) // 2,
        )
        self._zoom = new_zoom
        self.update()

    # ── 렌더링 ──────────────────────────────────
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(10, 10, 10))

        if self._pixmap_orig is None or self._pixmap_orig.isNull():
            p.setPen(QPen(QColor(68, 68, 68)))
            p.setFont(QFont("Arial", 13))
            p.drawText(self.rect(), Qt.AlignCenter,
                       f"[ {self._label_text} ]\n카메라 미연결")
            p.end()
            return

        fw = self.width()  / self._orig_w if self._orig_w > 0 else 1.0
        fh = self.height() / self._orig_h if self._orig_h > 0 else 1.0
        self._scale = min(fw, fh) * self._zoom
        sw = max(1, int(self._orig_w * self._scale))
        sh = max(1, int(self._orig_h * self._scale))

        ox = (self.width()  - sw) // 2 + self._pan.x()
        oy = (self.height() - sh) // 2 + self._pan.y()
        self._offset = QPoint(ox, oy)

        pix = self._pixmap_orig.scaled(
            sw, sh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )
        p.drawPixmap(ox, oy, pix)

        # 카메라 라벨
        p.setPen(QPen(QColor(100, 100, 100)))
        p.setFont(QFont("Arial", 10))
        p.drawText(8, 18, self._label_text)

        # 줌 퍼센트
        if abs(self._zoom - 1.0) > 0.01:
            p.setPen(QPen(QColor(200, 200, 200, 200)))
            p.drawText(8, self.height() - 8, f"{self._zoom * 100:.0f}%")

        p.end()


class MeasureValueCard(QFrame):
    """단일 측정값 카드 (공차 바 포함)"""
    def __init__(self, var_id: str, name: str, parent=None):
        super().__init__(parent)
        self.var_id = var_id
        self.setFrameShape(QFrame.StyledPanel)
        self.setFixedHeight(80)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(3)

        self._lbl_name = QLabel(f"{var_id} — {name}")
        self._lbl_name.setStyleSheet("font-size:11px; color:#888;")

        val_row = QHBoxLayout()
        self._lbl_value = QLabel("—")
        self._lbl_value.setStyleSheet(
            "font-size:22px; font-weight:500;"
        )
        self._lbl_unit = QLabel("mm")
        self._lbl_unit.setStyleSheet("font-size:11px; color:#888;")
        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("font-size:11px;")
        val_row.addWidget(self._lbl_value)
        val_row.addWidget(self._lbl_unit)
        val_row.addStretch()
        val_row.addWidget(self._lbl_status)

        # 공차 바
        self._bar = _ToleranceBar()
        self._bar.setFixedHeight(6)

        layout.addWidget(self._lbl_name)
        layout.addLayout(val_row)
        layout.addWidget(self._bar)

    def update_value(self, value_mm: float, nominal: float,
                     upper: float, lower: float, ok: bool):
        self._lbl_value.setText(f"{value_mm:.3f}")
        if ok:
            self._lbl_status.setText("OK")
            self._lbl_status.setStyleSheet(
                "font-size:11px; color:#4a9b5c; font-weight:500;"
            )
        else:
            self._lbl_status.setText("NG")
            self._lbl_status.setStyleSheet(
                "font-size:11px; color:#d94040; font-weight:500;"
            )
        self._bar.set_value(value_mm, nominal - lower, nominal + upper)


class _ToleranceBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._ratio = 0.5
        self._ok = True

    def set_value(self, value: float, low: float, high: float):
        if high <= low:
            return
        self._ratio = max(0.0, min(1.0,
            (value - low) / (high - low)
        ))
        self._ok = low <= value <= high
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        # 배경
        p.fillRect(0, 0, w, h, QColor("#2a2a2a"))
        # 범위 (20%~80%)
        rng_x = int(w * 0.2)
        rng_w = int(w * 0.6)
        color = QColor("#2a5c38") if self._ok else QColor("#5c2a2a")
        p.fillRect(rng_x, 0, rng_w, h, color)
        # 현재값 바늘
        needle_x = int(w * self._ratio) - 1
        color2 = QColor("#5bc87a") if self._ok else QColor("#d94040")
        p.fillRect(needle_x, 0, 3, h, color2)


class ResultBanner(QLabel):
    """상단 OK/NG 대형 배너"""
    def __init__(self, parent=None):
        super().__init__("대기 중", parent)
        self.setAlignment(Qt.AlignCenter)
        self.setFixedHeight(44)
        self.setStyleSheet(
            "background:#1a1a1a; color:#555; "
            "font-size:18px; font-weight:500; border-radius:6px;"
        )

    def set_result(self, result: JudgeResult, ng_reasons: list[str]):
        if result == JudgeResult.OK:
            self.setText("  ✓  OK")
            self.setStyleSheet(
                "background:#0d3320; color:#5bc87a; "
                "font-size:18px; font-weight:500; border-radius:6px;"
            )
        else:
            reason = ng_reasons[0] if ng_reasons else ""
            self.setText(f"  ✗  NG   {reason}")
            self.setStyleSheet(
                "background:#3a1010; color:#d94040; "
                "font-size:18px; font-weight:500; border-radius:6px;"
            )


# ─────────────────────────────────────────────
# 로그 패널
# ─────────────────────────────────────────────
class _LogSignalEmitter(QObject):
    """백그라운드 스레드 → 메인 스레드 안전 전달용 브릿지."""
    record_received = Signal(int, str)   # (levelno, formatted_text)


class _QtLogHandler(logging.Handler):
    """Python logging → LogPanel 연결 핸들러."""

    def __init__(self, emitter: _LogSignalEmitter):
        super().__init__(level=logging.INFO)   # 패널에는 INFO 이상만 표시
        self._emitter = emitter
        self.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-7s  %(name)s\n  %(message)s",
            datefmt="%H:%M:%S",
        ))

    def emit(self, record: logging.LogRecord):
        try:
            text = self.format(record)
            self._emitter.record_received.emit(record.levelno, text)
        except Exception:
            self.handleError(record)


class LogPanel(QWidget):
    """
    Python root logger 출력을 실시간으로 표시하는 패널.
    검사 화면 우측 하단에 배치.
    """
    _MAX_LINES = 500

    _LEVEL_COLOR = {
        logging.DEBUG:    "#666666",
        logging.INFO:     "#cccccc",
        logging.WARNING:  "#e8a020",
        logging.ERROR:    "#e05050",
        logging.CRITICAL: "#ff3333",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._emitter = _LogSignalEmitter()
        self._handler = _QtLogHandler(self._emitter)
        self._emitter.record_received.connect(self._append)
        self._build_ui()
        logging.getLogger().addHandler(self._handler)
        logging.getLogger().setLevel(logging.DEBUG)   # 모든 모듈 INFO/DEBUG 허용

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        # 헤더
        hdr = QHBoxLayout()
        lbl = QLabel("로그")
        lbl.setStyleSheet("font-size:11px; font-weight:600; color:#888;")
        btn_clear = QPushButton("지우기")
        btn_clear.setFixedSize(52, 22)
        btn_clear.setStyleSheet(
            "QPushButton{background:#2a2a2a; color:#888; border:1px solid #383838;"
            " border-radius:3px; font-size:11px;}"
            "QPushButton:hover{color:#ccc;}"
        )
        btn_clear.clicked.connect(self._clear)
        hdr.addWidget(lbl)
        hdr.addStretch()
        hdr.addWidget(btn_clear)
        lay.addLayout(hdr)

        # 텍스트 영역
        self._view = QTextEdit()
        self._view.setReadOnly(True)
        self._view.setFont(QFont("Consolas, Menlo, monospace", 11))
        self._view.setStyleSheet(
            "QTextEdit{"
            "  background:#0d0d0d; color:#cccccc;"
            "  border:1px solid #2a2a2a; border-radius:4px;"
            "  padding:4px;"
            "}"
        )
        self._view.document().setMaximumBlockCount(self._MAX_LINES)
        lay.addWidget(self._view, stretch=1)

    def _append(self, levelno: int, text: str):
        color = self._LEVEL_COLOR.get(levelno, "#cccccc")
        # HTML 특수문자 이스케이프
        safe = (text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;"))
        html = f'<span style="color:{color}; white-space:pre;">{safe}</span>'
        self._view.append(html)
        # 자동 스크롤
        sb = self._view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _clear(self):
        self._view.clear()

    def closeEvent(self, event):
        logging.getLogger().removeHandler(self._handler)
        super().closeEvent(event)


class InspectionPage(QWidget):
    def __init__(self, pipeline: InspectionPipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self._measure_cards: dict[str, MeasureValueCard] = {}
        self._cam_views: list[CameraView] = []
        self._build_ui()
        self.reload_cameras(pipeline.recipe.cameras)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # OK/NG 배너
        self.banner = ResultBanner()
        root.addWidget(self.banner)

        # 전체를 수평 Splitter로 — 카메라 영역 | 우측 패널
        h_splitter = QSplitter(Qt.Horizontal)
        h_splitter.setStyleSheet(
            "QSplitter::handle{background:#222; width:4px;}"
        )

        # 카메라 그리드 컨테이너 — resizeEvent에서 4:3 높이를 강제
        class _CamContainer(QWidget):
            """카메라 그리드를 감싸며 4:3 비율을 유지하는 컨테이너."""
            def hasHeightForWidth(self):
                return True
            def heightForWidth(self, w):
                return w * 3 // 4
            def resizeEvent(self, e):
                super().resizeEvent(e)
                w = e.size().width()
                target_h = w * 3 // 4
                if abs(e.size().height() - target_h) > 4:
                    self.setFixedHeight(target_h)

        self._cam_grid_widget = _CamContainer()
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        self._cam_grid_widget.setSizePolicy(sp)
        self.cam_grid = QGridLayout(self._cam_grid_widget)
        self.cam_grid.setSpacing(6)
        h_splitter.addWidget(self._cam_grid_widget)

        # 우측 패널 — 측정값(위) + 로그(아래) QSplitter
        right_splitter = QSplitter(Qt.Vertical)
        right_splitter.setMinimumWidth(220)
        right_splitter.setMaximumWidth(320)
        right_splitter.setStyleSheet("QSplitter::handle{background:#222; height:4px;}")

        # ── 측정값 패널 ──
        self._side_panel = QWidget()
        self._side_layout = QVBoxLayout(self._side_panel)
        self._side_layout.setSpacing(6)
        self._side_layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel("측정값")
        lbl.setStyleSheet("font-size:11px; font-weight:500; color:#888;")
        self._side_layout.addWidget(lbl)
        self._side_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._side_panel)
        scroll.setStyleSheet("border:none;")
        right_splitter.addWidget(scroll)

        # ── 로그 패널 ──
        self.log_panel = LogPanel()
        right_splitter.addWidget(self.log_panel)

        # 초기 비율: 측정값 40% / 로그 60%
        right_splitter.setStretchFactor(0, 2)
        right_splitter.setStretchFactor(1, 3)

        h_splitter.addWidget(right_splitter)
        h_splitter.setStretchFactor(0, 4)   # 카메라 영역 넓게
        h_splitter.setStretchFactor(1, 1)   # 우측 패널 좁게

        root.addWidget(h_splitter, stretch=1)

    def reload_cameras(self, cameras):
        """레시피 카메라 목록에 맞게 뷰 재구성"""
        # 기존 뷰 제거
        for v in self._cam_views:
            self.cam_grid.removeWidget(v)
            v.deleteLater()
        self._cam_views.clear()

        n = len(cameras) if cameras else 1
        # 컬럼 수: 1→1, 2→2, 3-4→2, 5-6→3, ...
        cols = 1 if n == 1 else 2 if n <= 4 else 3

        for i, cam in enumerate(cameras if cameras else [None]):
            label = cam.label if cam else f"CAM {i}"
            view = CameraView(label)
            self._cam_views.append(view)
            self.cam_grid.addWidget(view, i // cols, i % cols)

    def update_frame(self, frame: InspectionFrame):
        # 배너
        self.banner.set_result(frame.final_result, frame.ng_reasons)

        # 카메라 이미지
        for cf in frame.camera_frames:
            idx = cf.camera_index
            if idx < len(self._cam_views):
                img = cf.result_image if cf.result_image is not None \
                    else cf.image
                self._cam_views[idx].update_image(img)

        # 측정값 카드 동적 생성/업데이트
        for var in frame.all_spc_variables:
            if var.id not in self._measure_cards:
                card = MeasureValueCard(var.id, var.name)
                self._measure_cards[var.id] = card
                # stretch 전에 삽입
                self._side_layout.insertWidget(
                    self._side_layout.count() - 1, card
                )
            self._measure_cards[var.id].update_value(
                var.value_mm, var.nominal_mm,
                var.upper_tol, var.lower_tol,
                var.in_tolerance,
            )
