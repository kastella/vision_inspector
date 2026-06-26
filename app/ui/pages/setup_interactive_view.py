"""
app/ui/pages/setup_interactive_view.py
설정 화면의 줌·팬·드로잉 인터랙티브 이미지 뷰어(_InteractiveView).

· 휠/트랙패드: 줌, 좌클릭 드래그: 패닝(또는 도형 그리기), 더블클릭: 리셋
· line/rect 모드에서 ROI 도형을 이미지 좌표계로 방출(shape_done)

원래 setup_page.py 안에 있던 자립 위젯을 가독성을 위해 분리했다.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal, QPoint, QEvent
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import QWidget, QSizePolicy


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
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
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

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return w * 3 // 4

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
