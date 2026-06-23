"""
app/ui/pages/inspection_page.py
메인 검사 화면 — 라이브 뷰 + 측정값 패널
"""
from __future__ import annotations
import logging
from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
    QLabel, QSizePolicy,
    QTextEdit, QPushButton,
)
from PySide6.QtCore import Qt, Signal, QObject, QPoint, QEvent
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QFont, QPen
import numpy as np

from app.core.inspection_result import InspectionFrame, JudgeResult
from app.core.pipeline import InspectionPipeline
from app.ui._ui_loader import load_ui

_UI_PATH = Path(__file__).parent / "inspection_page.ui"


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


class JudgeBanner(QWidget):
    """종합 판정 결과 대형 디스플레이 — 형광색 OK / NG"""

    _BG_OK   = QColor(0,   18,  0)
    _FG_OK   = QColor(57,  255, 20)    # 형광 초록
    _BG_NG   = QColor(24,  0,   0)
    _FG_NG   = QColor(255, 45,  45)    # 형광 빨강
    _BG_IDLE = QColor(13,  13,  13)
    _FG_IDLE = QColor(55,  55,  55)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._bg   = self._BG_IDLE
        self._fg   = self._FG_IDLE
        self._text = "—"

    def set_result(self, result: JudgeResult):
        if result == JudgeResult.OK:
            self._bg, self._fg, self._text = self._BG_OK, self._FG_OK, "OK"
        else:
            self._bg, self._fg, self._text = self._BG_NG, self._FG_NG, "NG"
        self.update()

    def reset(self):
        self._bg, self._fg, self._text = self._BG_IDLE, self._FG_IDLE, "—"
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), self._bg)

        px = max(20, int(min(self.width() * 0.55, self.height() * 0.65)))
        font = QFont("Arial Black, Arial")
        font.setBold(True)
        font.setPixelSize(px)
        p.setFont(font)

        glow = QColor(self._fg)
        glow.setAlpha(40)
        p.setPen(glow)
        for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4),
                       (-3, -3), (3, 3), (-3, 3), (3, -3)):
            p.drawText(self.rect().translated(dx, dy), Qt.AlignCenter, self._text)

        p.setPen(self._fg)
        p.drawText(self.rect(), Qt.AlignCenter, self._text)
        p.end()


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
        font = QFont("Menlo, Monaco, Courier New", 11)
        font.setStyleHint(QFont.Monospace)
        self._view.setFont(font)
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

    def __del__(self):
        try:
            logging.getLogger().removeHandler(self._handler)
        except Exception:
            pass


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


class InspectionPage(QWidget):
    def __init__(self, pipeline: InspectionPipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self._cam_views: list[CameraView] = []
        self._build_ui()
        self.reload_cameras(pipeline.recipe.cameras)

    def _build_ui(self):
        load_ui(self, _UI_PATH,
                custom_widgets=[ResultBanner, JudgeBanner, LogPanel, _CamContainer])

        # cam_grid 레이아웃은 런타임에 생성 (.ui에는 레이아웃 없음)
        self.cam_grid = QGridLayout(self._cam_grid_widget)
        self.cam_grid.setSpacing(6)

        # 스플리터 초기 비율
        self.h_splitter.setStretchFactor(0, 4)
        self.h_splitter.setStretchFactor(1, 1)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 1)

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
        self.banner.set_result(frame.final_result, frame.ng_reasons)
        self.judge_banner.set_result(frame.final_result)

        for cf in frame.camera_frames:
            idx = cf.camera_index
            if idx < len(self._cam_views):
                img = cf.result_image if cf.result_image is not None \
                    else cf.image
                self._cam_views[idx].update_image(img)
