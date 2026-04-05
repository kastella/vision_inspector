"""
app/ui/dialogs/calibration_dialog.py

캘리브레이션 다이얼로그 — 참조물(자/눈금) 위에 선을 그려 px/mm 계산.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDoubleSpinBox, QFileDialog, QSizePolicy, QWidget,
    QFormLayout, QFrame,
)


class _CalibView(QLabel):
    """참조물 이미지 위에 선을 드래그해서 픽셀 거리를 반환."""
    line_drawn = Signal(float)   # pixel_distance

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(600, 400)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#0d1117; border:1px solid #333;")
        self.setText("이미지를 열어 참조물 위에 선을 드래그하세요.")
        self.setFont(QFont("Arial", 11))
        self._pix: QPixmap | None = None
        self._p1: tuple | None = None
        self._p2: tuple | None = None
        self._drawing = False
        self.setCursor(Qt.CrossCursor)

    def load_image(self, path: str):
        self._pix = QPixmap(path)
        if self._pix.isNull():
            import cv2
            raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                rgb = img[:, :, ::-1].copy()
                qi = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
                self._pix = QPixmap.fromImage(qi)
        self._p1 = self._p2 = None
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

    # ── 좌표 변환 ────────────────────────────────
    def _display_rect(self):
        if not self._pix or self._pix.isNull():
            return None
        scaled = self._pix.scaled(self.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation)
        x = (self.width()  - scaled.width())  // 2
        y = (self.height() - scaled.height()) // 2
        return x, y, scaled.width(), scaled.height()

    def _d2i(self, px, py):
        dr = self._display_rect()
        if dr is None or not self._pix:
            return px, py
        dx, dy, dw, dh = dr
        iw, ih = self._pix.width(), self._pix.height()
        return (px - dx) * iw / max(dw, 1), (py - dy) * ih / max(dh, 1)

    def _i2d(self, ix, iy):
        dr = self._display_rect()
        if dr is None or not self._pix:
            return ix, iy
        dx, dy, dw, dh = dr
        iw, ih = self._pix.width(), self._pix.height()
        return int(ix * dw / max(iw, 1)) + dx, int(iy * dh / max(ih, 1)) + dy

    # ── 마우스 ───────────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._pix:
            self._drawing = True
            self._p1 = self._d2i(e.pos().x(), e.pos().y())
            self._p2 = self._p1
            self.update()

    def mouseMoveEvent(self, e):
        if self._drawing:
            self._p2 = self._d2i(e.pos().x(), e.pos().y())
            self.update()

    def mouseReleaseEvent(self, e):
        if not self._drawing or e.button() != Qt.LeftButton:
            return
        self._p2 = self._d2i(e.pos().x(), e.pos().y())
        self._drawing = False
        if self._p1 and self._p2:
            dist = float(np.hypot(self._p2[0] - self._p1[0],
                                  self._p2[1] - self._p1[1]))
            self.line_drawn.emit(dist)
        self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        if not (self._p1 and self._p2):
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        dp1 = self._i2d(*self._p1)
        dp2 = self._i2d(*self._p2)
        painter.setPen(QPen(QColor("#ffc800"), 2))
        painter.drawLine(dp1[0], dp1[1], dp2[0], dp2[1])
        for pt in (dp1, dp2):
            painter.setBrush(QColor("#ffc800"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(*pt), 5, 5)
        painter.end()


class CalibrationDialog(QDialog):
    """
    px/mm 계산 다이얼로그.

    사용법:
      1. 참조 이미지 열기 (자, 체커보드 등)
      2. 알고 있는 두 점 위에 선 드래그
      3. 실제 거리(mm) 입력
      4. [적용] → px_per_mm 반환

    결과는 dialog.result_px_per_mm 에 저장.
    """

    def __init__(self, parent=None, initial_image: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("캘리브레이션 — px/mm 계산")
        self.resize(800, 560)
        self.result_px_per_mm: float = 0.0
        self._pixel_dist: float = 0.0
        self._build_ui()
        if initial_image:
            self._view.load_image(initial_image)
            self._img_lbl.setText(Path(initial_image).name)

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # 이미지 불러오기
        top = QHBoxLayout()
        self._img_lbl = QLabel("(이미지 없음)")
        self._img_lbl.setStyleSheet("color:#888; font-size:11px;")
        btn_open = QPushButton("이미지 열기")
        btn_open.setFixedWidth(100)
        btn_open.clicked.connect(self._open_image)
        top.addWidget(QLabel("참조 이미지:"))
        top.addWidget(self._img_lbl, stretch=1)
        top.addWidget(btn_open)
        lay.addLayout(top)

        hint = QLabel("참조물의 알고 있는 두 점 위에 선을 드래그하세요.")
        hint.setStyleSheet("color:#aaa9fc; font-size:11px;")
        lay.addWidget(hint)

        self._view = _CalibView()
        self._view.line_drawn.connect(self._on_line_drawn)
        lay.addWidget(self._view, stretch=1)

        # 계산 폼
        frm = QFrame(); frm.setFrameShape(QFrame.StyledPanel)
        f = QFormLayout(frm); f.setContentsMargins(10, 8, 10, 8); f.setSpacing(6)

        self._px_lbl = QLabel("—  px")
        self._px_lbl.setStyleSheet("color:#aaa9fc;")
        self._real_mm = QDoubleSpinBox()
        self._real_mm.setRange(0.001, 9999); self._real_mm.setDecimals(3)
        self._real_mm.setSuffix(" mm"); self._real_mm.setValue(10.0)
        self._real_mm.valueChanged.connect(self._recalc)
        self._result_lbl = QLabel("—  px/mm")
        self._result_lbl.setStyleSheet("font-weight:bold; font-size:14px; color:#00dc64;")

        f.addRow("측정 픽셀 거리:", self._px_lbl)
        f.addRow("실제 거리 (mm):",  self._real_mm)
        f.addRow("계산된 px/mm:",    self._result_lbl)
        lay.addWidget(frm)

        # 버튼
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("취소")
        btn_cancel.clicked.connect(self.reject)
        self._btn_apply = QPushButton("적용")
        self._btn_apply.setStyleSheet(
            "background:#2a5298; color:white; font-weight:bold; padding:6px 20px;"
        )
        self._btn_apply.setEnabled(False)
        self._btn_apply.clicked.connect(self._apply)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(self._btn_apply)
        lay.addLayout(btn_row)

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "참조 이미지 선택", "",
            "이미지 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)"
        )
        if path:
            self._view.load_image(path)
            self._img_lbl.setText(Path(path).name)

    def _on_line_drawn(self, dist_px: float):
        self._pixel_dist = dist_px
        self._px_lbl.setText(f"{dist_px:.2f}  px")
        self._recalc()

    def _recalc(self):
        real_mm = self._real_mm.value()
        if self._pixel_dist > 0 and real_mm > 0:
            px_mm = self._pixel_dist / real_mm
            self._result_lbl.setText(f"{px_mm:.4f}  px/mm")
            self.result_px_per_mm = px_mm
            self._btn_apply.setEnabled(True)
        else:
            self._result_lbl.setText("—  px/mm")
            self._btn_apply.setEnabled(False)

    def _apply(self):
        self.accept()
