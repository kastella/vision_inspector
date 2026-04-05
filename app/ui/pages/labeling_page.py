"""
app/ui/pages/labeling_page.py
이미지 분류 라벨링 탭

UX:
  - 클래스 버튼 클릭 or 숫자키 1-9 → 현재 이미지에 라벨 지정 + 자동 저장
  - 라벨 지정 후 자동으로 다음 이미지로 이동 (토글 가능)
  - ROI: 드래그로 설정 → 내보내기 시 해당 영역만 크롭해서 저장
          실시간 검사 시에는 파이프라인에서 메모리 크롭으로 처리
  - 이미지 목록: 라벨된 항목은 해당 클래스 색상으로 표시
  - 내보내기: YOLO 분류 폴더 구조 (split/class_name/image.jpg)
"""
from __future__ import annotations
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QPoint, QRect, QSize, Signal
from PySide6.QtGui import (
    QPainter, QPen, QColor, QPixmap, QImage,
    QFont, QBrush, QShortcut, QKeySequence,
)
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton,
    QLineEdit, QFileDialog, QMessageBox,
    QSizePolicy, QButtonGroup, QCheckBox, QAbstractItemView,
)

# ── 색상 팔레트 ──────────────────────────────────
_PALETTE = [
    QColor(255, 80,  80), QColor( 80, 200,  80), QColor( 80, 140, 255),
    QColor(255, 200,   0), QColor(200,  80, 255), QColor(  0, 220, 220),
    QColor(255, 140,   0), QColor(180, 255,  80), QColor(255,  80, 200),
    QColor( 80, 255, 200),
]

def _cls_color(cls_id: int) -> QColor:
    return _PALETTE[cls_id % len(_PALETTE)]


def _cv2_imread(path: Path):
    """한글/유니코드 경로 대응 cv2 이미지 로드"""
    import cv2
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ── 이미지 뷰어 (ROI 드래그 지원) ────────────────
class ImageViewer(QLabel):
    """
    이미지 표시 + 현재 라벨 오버레이 + ROI 드래그 설정
    roi_updated(list): [x, y, w, h] 원본 픽셀 좌표
    """
    roi_updated = Signal(list)

    MODE_VIEW = "view"
    MODE_ROI  = "roi"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#0d1117;")
        self.setText("폴더를 열어 이미지를 선택하세요")
        self.setFocusPolicy(Qt.StrongFocus)

        self._pixmap_orig: Optional[QPixmap] = None
        self._orig_w = 1;  self._orig_h = 1
        self._scale  = 1.0
        self._offset = QPoint(0, 0)

        self._label_text  = ""
        self._label_color = QColor(80, 200, 80)
        self._roi: list[int] = []

        self._mode = self.MODE_VIEW
        self._drag_start: Optional[QPoint] = None
        self._drag_rect:  Optional[QRect]  = None

        # ── 줌 / 패닝 ──
        self._zoom: float         = 1.0
        self._pan:  QPoint        = QPoint(0, 0)
        self._pan_start: Optional[QPoint] = None
        self._pan_base:  QPoint           = QPoint(0, 0)

    def load_image(self, img_path: Path, label_text: str = "",
                   label_color: QColor = None):
        img = _cv2_imread(img_path)
        if img is None:
            self.setText(f"로드 실패: {img_path.name}")
            self._pixmap_orig = None
            return
        self._orig_h, self._orig_w = img.shape[:2]
        rgb = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, self._orig_w, self._orig_h,
                      self._orig_w * 3, QImage.Format_RGB888)
        self._pixmap_orig = QPixmap.fromImage(qimg)
        self._label_text  = label_text
        self._label_color = label_color or QColor(80, 200, 80)
        # 줌·패닝은 유지 — 명시적 리셋(더블클릭 or R키)까지 고정
        self._render()

    def set_label_overlay(self, text: str, color: QColor):
        self._label_text  = text
        self._label_color = color
        self._render()

    def set_roi(self, roi: list[int]):
        self._roi = roi
        self._render()

    def set_mode(self, mode: str):
        self._mode = mode

    # ── 마우스 ──────────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self._mode == self.MODE_ROI:
                self._drag_start = e.position().toPoint()
                self._drag_rect  = None
            else:
                # VIEW 모드: 좌클릭 드래그 = 패닝
                self._pan_start = e.position().toPoint()
                self._pan_base  = QPoint(self._pan)
                self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._pan_start is not None and e.buttons() & Qt.LeftButton \
                and self._mode == self.MODE_VIEW:
            self.setCursor(Qt.ClosedHandCursor)
            delta     = e.position().toPoint() - self._pan_start
            self._pan = self._pan_base + delta
            self._render()
            return
        if self._drag_start and self._mode == self.MODE_ROI:
            self._drag_rect = QRect(
                self._drag_start, e.position().toPoint()
            ).normalized()
            self._render()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self._pan_start is not None and self._mode == self.MODE_VIEW:
                self._pan_start = None
                self.setCursor(Qt.ArrowCursor)
                return
            if (self._mode == self.MODE_ROI
                    and self._drag_rect and self._drag_start):
                p1 = self._view_to_img(self._drag_rect.topLeft())
                p2 = self._view_to_img(self._drag_rect.bottomRight())
                roi = [p1.x(), p1.y(), p2.x() - p1.x(), p2.y() - p1.y()]
                self._roi = roi
                self.roi_updated.emit(roi)
                self.set_mode(self.MODE_VIEW)
                self._drag_start = None
                self._drag_rect  = None
                self._render()

    def mouseDoubleClickEvent(self, e):
        """더블클릭 — 줌/패닝 리셋"""
        if e.button() == Qt.LeftButton and self._mode == self.MODE_VIEW:
            self._zoom = 1.0
            self._pan  = QPoint(0, 0)
            self._render()

    def wheelEvent(self, e):
        """두 손가락 스크롤 / 스크롤 휠 — 커서 위치 기준 줌"""
        if self._pixmap_orig is None:
            return
        pos   = e.position().toPoint()
        delta = e.angleDelta().y()
        if delta == 0:
            return
        self._apply_zoom(1.15 if delta > 0 else 1 / 1.15, pos)

    def event(self, e):
        """핀치 제스처 (macOS 트랙패드) 처리"""
        from PySide6.QtCore import QEvent
        if e.type() == QEvent.Type.NativeGesture:
            try:
                from PySide6.QtCore import Qt as _Qt
                if e.gestureType() == _Qt.NativeGestureType.ZoomNativeGesture:
                    factor = 1.0 + e.value()
                    pos    = e.position().toPoint()
                    self._apply_zoom(factor, pos)
                    return True
            except Exception:
                pass
        return super().event(e)

    def _apply_zoom(self, factor: float, pos: QPoint):
        """pos(위젯 좌표) 기준으로 factor 배율 줌 적용"""
        if self._pixmap_orig is None:
            return
        new_zoom = max(0.2, min(30.0, self._zoom * factor))
        img_x = (pos.x() - self._offset.x()) / self._scale
        img_y = (pos.y() - self._offset.y()) / self._scale

        fw  = self.width()  / self._orig_w if self._orig_w > 0 else 1.0
        fh  = self.height() / self._orig_h if self._orig_h > 0 else 1.0
        ns  = min(fw, fh) * new_zoom
        nsw = max(1, int(self._orig_w * ns))
        nsh = max(1, int(self._orig_h * ns))
        self._pan  = QPoint(
            pos.x() - int(img_x * ns) - (self.width()  - nsw) // 2,
            pos.y() - int(img_y * ns) - (self.height() - nsh) // 2,
        )
        self._zoom = new_zoom
        self._render()

    # ── 렌더링 ───────────────────────────────────
    def _render(self):
        if self._pixmap_orig is None:
            return

        fw = self.width()  / self._orig_w if self._orig_w > 0 else 1.0
        fh = self.height() / self._orig_h if self._orig_h > 0 else 1.0
        fit          = min(fw, fh)
        self._scale  = fit * self._zoom
        sw = max(1, int(self._orig_w * self._scale))
        sh = max(1, int(self._orig_h * self._scale))

        base_ox = (self.width()  - sw) // 2
        base_oy = (self.height() - sh) // 2
        ox = base_ox + self._pan.x()
        oy = base_oy + self._pan.y()
        self._offset = QPoint(ox, oy)

        pix = self._pixmap_orig.scaled(
            sw, sh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )

        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)

        # ROI 오버레이
        if self._roi and len(self._roi) == 4:
            rx, ry, rw, rh = self._roi
            vx1, vy1 = self._i2v(rx, ry)
            vx2, vy2 = self._i2v(rx + rw, ry + rh)
            p.setPen(QPen(QColor(0, 255, 200, 200), 2, Qt.DashLine))
            p.drawRect(vx1, vy1, vx2 - vx1, vy2 - vy1)
            p.fillRect(vx1, vy1, vx2 - vx1, vy2 - vy1,
                       QColor(0, 255, 200, 20))
            p.setPen(QPen(QColor(0, 255, 200)))
            p.setFont(QFont("Arial", 9))
            p.drawText(vx1 + 4, vy1 - 4, "ROI")

        # ROI 드래그 중 사각형
        if self._drag_rect:
            dr = self._drag_rect.translated(-ox, -oy)
            p.setPen(QPen(QColor(0, 200, 255), 2, Qt.DashLine))
            p.drawRect(dr)

        # 라벨 오버레이
        if self._label_text:
            font = QFont("Arial", 18, QFont.Bold)
            p.setFont(font)
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(self._label_text) + 20
            th = fm.height() + 10
            p.fillRect(0, 0, tw, th, QBrush(QColor(0, 0, 0, 160)))
            p.setPen(QPen(self._label_color))
            p.drawText(10, th - 7, self._label_text)

        p.end()

        final = QPixmap(self.size())
        final.fill(QColor(13, 17, 23))
        fp = QPainter(final)
        fp.drawPixmap(ox, oy, pix)

        # 줌 표시
        if abs(self._zoom - 1.0) > 0.01:
            fp.setPen(QPen(QColor(200, 200, 200, 200)))
            fp.setFont(QFont("Arial", 10))
            fp.drawText(8, self.height() - 8, f"{self._zoom * 100:.0f}%")

        fp.end()
        self.setPixmap(final)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._render()

    def _i2v(self, x, y):
        return int(x * self._scale), int(y * self._scale)

    def _view_to_img(self, pt: QPoint) -> QPoint:
        s = self._scale if self._scale > 0 else 1.0
        x = int((pt.x() - self._offset.x()) / s)
        y = int((pt.y() - self._offset.y()) / s)
        return QPoint(max(0, min(x, self._orig_w - 1)),
                      max(0, min(y, self._orig_h - 1)))

    def keyPressEvent(self, e):
        e.ignore()   # 부모(LabelingPage)가 처리


# ── 라벨링 페이지 ─────────────────────────────────
class LabelingPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._img_dir:   Optional[Path] = None
        self._img_files: list[Path]     = []
        self._cur_idx:   int            = 0
        self._classes:   list[str]      = ["OK", "NG"]
        self._labels:    dict[str, int] = {}   # stem → class_id
        self._roi:       list[int]      = []   # [x,y,w,h] 전역 ROI
        self._build_ui()

    # ── UI ───────────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_toolbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_file_panel(), 0)
        body.addWidget(self._build_viewer_area(), 1)
        root.addLayout(body, 1)

        root.addWidget(self._build_class_bar())
        self._refresh_class_buttons()
        self._register_shortcuts()

    def _register_shortcuts(self):
        """포커스 위치와 무관하게 동작하는 단축키 등록"""
        ctx = Qt.WidgetWithChildrenShortcut

        # 이미지 탐색
        for key, fn in [
            (Qt.Key_Left,  self._prev_image),
            (Qt.Key_Right, self._next_image),
            (Qt.Key_A,     self._prev_image),
            (Qt.Key_D,     self._next_image),
        ]:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(ctx)
            sc.activated.connect(fn)

        # 클래스 선택 (1~9)
        for i in range(9):
            key = getattr(Qt, f"Key_{i+1}")
            idx = i
            sc  = QShortcut(QKeySequence(key), self)
            sc.setContext(ctx)
            sc.activated.connect(lambda _i=idx: self._assign_label(_i)
                                 if _i < len(self._classes) else None)

        # 줌 리셋
        sc_r = QShortcut(QKeySequence(Qt.Key_R), self)
        sc_r.setContext(ctx)
        sc_r.activated.connect(self._reset_zoom)

        # 저장
        sc_s = QShortcut(QKeySequence(Qt.Key_S), self)
        sc_s.setContext(ctx)
        sc_s.activated.connect(self._save_current)

        # 사진 삭제 (Delete / Backspace)
        for key in (Qt.Key_Delete, Qt.Key_Backspace):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(ctx)
            sc.activated.connect(self._delete_current_image)

    def _reset_zoom(self):
        self._viewer._zoom = 1.0
        self._viewer._pan  = QPoint(0, 0)
        self._viewer._render()

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(40)
        bar.setStyleSheet(
            "QWidget { background:#161b22; border-bottom:1px solid #30363d; color:#e6edf3; }"
            "QLabel  { color:#e6edf3; }"
            "QCheckBox { color:#e6edf3; }"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 0, 8, 0)

        btn_open = QPushButton("📂 폴더 열기")
        btn_open.setFixedHeight(28)
        btn_open.clicked.connect(self._open_folder)

        btn_yaml = QPushButton("📄 yaml 열기")
        btn_yaml.setFixedHeight(28)
        btn_yaml.setToolTip("dataset.yaml을 불러와 기존 라벨 수정")
        btn_yaml.clicked.connect(self._open_yaml)

        # ROI 관련
        self._btn_roi = QPushButton("✂ ROI 설정")
        self._btn_roi.setCheckable(True)
        self._btn_roi.setFixedHeight(28)
        self._btn_roi.setToolTip("드래그로 ROI 지정 — 내보내기 시 해당 영역만 크롭 저장")
        self._btn_roi.toggled.connect(self._on_roi_toggle)

        self._btn_roi_clear = QPushButton("ROI 해제")
        self._btn_roi_clear.setFixedHeight(28)
        self._btn_roi_clear.clicked.connect(self._clear_roi)

        self._roi_label = QLabel("ROI: 없음")
        self._roi_label.setStyleSheet("color:#adbac7; font-size:11px;")

        self._chk_auto_next = QCheckBox("자동 다음")
        self._chk_auto_next.setChecked(True)
        self._chk_auto_next.setToolTip("라벨 지정 후 자동으로 다음 이미지로 이동")
        self._chk_auto_next.setStyleSheet("color:#e6edf3;")

        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color:#56d364; font-size:11px; font-weight:500;")

        self._cls_input = QLineEdit()
        self._cls_input.setPlaceholderText("클래스명 입력")
        self._cls_input.setFixedWidth(120)
        self._cls_input.setFixedHeight(26)
        self._cls_input.returnPressed.connect(self._add_class)
        btn_add = QPushButton("+")
        btn_add.setFixedSize(26, 26)
        btn_add.clicked.connect(self._add_class)

        btn_del = QPushButton("−")
        btn_del.setFixedSize(26, 26)
        btn_del.setToolTip("입력창의 클래스명 삭제 (또는 클래스 버튼 우클릭)")
        btn_del.clicked.connect(self._delete_class_by_input)

        self._btn_save = QPushButton("💾 저장  [S]")
        self._btn_save.setFixedHeight(28)
        self._btn_save.setStyleSheet(
            "QPushButton { color:#79c0ff; border:1px solid #79c0ff; border-radius:4px; padding:0 8px; font-weight:600; }"
            "QPushButton:hover { background:#79c0ff22; }"
            "QPushButton:pressed { background:#79c0ff44; }"
        )
        self._btn_save.clicked.connect(self._save_current)

        btn_delete_img = QPushButton("🗑 사진 삭제")
        btn_delete_img.setFixedHeight(28)
        btn_delete_img.setStyleSheet(
            "QPushButton { color:#f85149; border:1px solid #f85149; border-radius:4px; padding:0 8px; }"
            "QPushButton:hover { background:#f8514922; }"
        )
        btn_delete_img.clicked.connect(self._delete_current_image)

        btn_export = QPushButton("📦 내보내기")
        btn_export.setFixedHeight(28)
        btn_export.clicked.connect(self._export_dataset)

        lay.addWidget(btn_open)
        lay.addWidget(btn_yaml)
        lay.addSpacing(8)
        lay.addWidget(self._btn_roi)
        lay.addWidget(self._btn_roi_clear)
        lay.addWidget(self._roi_label)
        lay.addSpacing(12)
        lay.addWidget(self._chk_auto_next)
        lay.addSpacing(16)
        lay.addWidget(QLabel("클래스:"))
        lay.addWidget(self._cls_input)
        lay.addWidget(btn_add)
        lay.addWidget(btn_del)
        lay.addStretch()
        lay.addWidget(self._lbl_status)
        lay.addSpacing(16)
        lay.addWidget(self._btn_save)
        lay.addSpacing(4)
        lay.addWidget(btn_delete_img)
        lay.addWidget(btn_export)
        return bar

    def _build_file_panel(self) -> QWidget:
        w = QWidget()
        w.setFixedWidth(180)
        w.setStyleSheet("background:#0d1117; border-right:1px solid #21262d;")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        self._img_list = QListWidget()
        self._img_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._img_list.setStyleSheet(
            "QListWidget { background:#0d1117; color:#e6edf3; border:none; font-size:11px; }"
            "QListWidget::item { padding:2px 4px; }"
            "QListWidget::item:selected { background:#1f6feb; color:#ffffff; }"
            "QListWidget::item:hover { background:#21262d; }"
        )
        self._img_list.currentRowChanged.connect(self._on_list_row_changed)
        lay.addWidget(self._img_list)

        nav = QHBoxLayout()
        self._btn_prev = QPushButton("◀")
        self._btn_next = QPushButton("▶")
        self._btn_prev.setFixedHeight(26)
        self._btn_next.setFixedHeight(26)
        self._btn_prev.clicked.connect(self._prev_image)
        self._btn_next.clicked.connect(self._next_image)
        self._lbl_idx = QLabel("0 / 0")
        self._lbl_idx.setAlignment(Qt.AlignCenter)
        self._lbl_idx.setStyleSheet("color:#adbac7; font-size:11px;")
        nav.addWidget(self._btn_prev)
        nav.addWidget(self._lbl_idx)
        nav.addWidget(self._btn_next)
        lay.addLayout(nav)
        return w

    def _build_viewer_area(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self._viewer = ImageViewer()
        self._viewer.roi_updated.connect(self._on_roi_updated)
        lay.addWidget(self._viewer)
        return w

    def _build_class_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(52)
        bar.setStyleSheet("background:#161b22; border-top:1px solid #30363d;")
        self._class_bar_layout = QHBoxLayout(bar)
        self._class_bar_layout.setContentsMargins(8, 6, 8, 6)
        self._class_bar_layout.setSpacing(8)
        self._cls_btn_group = QButtonGroup(self)
        self._cls_btn_group.setExclusive(False)
        self._cls_btn_group.idClicked.connect(self._assign_label)

        self._class_bar_layout.addStretch()

        btn_auto = QPushButton("파일명 자동 분류")
        btn_auto.setFixedHeight(36)
        btn_auto.setToolTip("리스트에 올라온 파일명에서 클래스를 파싱해 일괄 라벨링")
        btn_auto.setStyleSheet(
            "QPushButton { background:#2a5298; color:white; border-radius:4px;"
            " font-weight:600; padding:0 12px; }"
            "QPushButton:hover { background:#3a62a8; }"
        )
        btn_auto.clicked.connect(self._auto_label_by_name)
        self._class_bar_layout.addWidget(btn_auto)
        return bar

    # ── 클래스 버튼 ──────────────────────────────
    def _refresh_class_buttons(self):
        while self._class_bar_layout.count() > 1:
            item = self._class_bar_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for btn in self._cls_btn_group.buttons():
            self._cls_btn_group.removeButton(btn)

        for i, cls_name in enumerate(self._classes):
            color  = _cls_color(i)
            hotkey = str(i + 1) if i < 9 else ""
            label  = f"[{hotkey}]  {cls_name}" if hotkey else cls_name
            btn = QPushButton(label)
            btn.setFixedHeight(36)
            btn.setMinimumWidth(100)
            btn.setStyleSheet(
                f"QPushButton {{"
                f"  background:#21262d; color:#e6edf3;"
                f"  border:1px solid #444;"
                f"  border-left:4px solid {color.name()};"
                f"  border-radius:4px;"
                f"  font-weight:600; font-size:13px; padding:0 10px;"
                f"}}"
                f"QPushButton:hover {{"
                f"  background:{color.name()}44; color:#ffffff;"
                f"  border-left:4px solid {color.name()};"
                f"}}"
                f"QPushButton:pressed {{"
                f"  background:{color.name()}88;"
                f"}}"
            )
            cls_name_captured = cls_name
            btn.setContextMenuPolicy(Qt.CustomContextMenu)
            btn.customContextMenuRequested.connect(
                lambda _, n=cls_name_captured: self._request_remove_class(n)
            )
            self._cls_btn_group.addButton(btn, i)
            self._class_bar_layout.insertWidget(
                self._class_bar_layout.count() - 1, btn
            )

    def _add_class(self):
        name = self._cls_input.text().strip()
        if name and name not in self._classes:
            self._classes.append(name)
            self._refresh_class_buttons()
            self._cls_input.clear()

    def _delete_class_by_input(self):
        """입력창에 적힌 이름으로 클래스 삭제"""
        name = self._cls_input.text().strip()
        if name:
            self._remove_class(name)
            self._cls_input.clear()

    def _request_remove_class(self, name: str):
        """우클릭 핸들러 — 이벤트 처리 완료 후 삭제 (버튼 고착 방지)"""
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._remove_class(name))

    def _remove_class(self, name: str):
        if name not in self._classes:
            return
        if len(self._classes) <= 1:
            self._lbl_status.setText("클래스는 최소 1개 이상 필요합니다")
            return
        idx = self._classes.index(name)
        self._classes.pop(idx)
        # 삭제된 클래스를 가리키던 라벨 → 0번으로 초기화
        for stem, cid in list(self._labels.items()):
            if cid == idx:
                del self._labels[stem]
            elif cid > idx:
                self._labels[stem] = cid - 1
        self._refresh_class_buttons()
        # 목록 색상 갱신
        for i, p in enumerate(self._img_files):
            item = self._img_list.item(i)
            if item:
                cid = self._labels.get(p.stem)
                if cid is not None:
                    item.setForeground(_cls_color(cid))
                else:
                    item.setForeground(QColor("#c9d1d9"))

    # ── 라벨 지정 ────────────────────────────────
    def _assign_label(self, cls_id: int):
        if not self._img_files:
            return
        img_path = self._img_files[self._cur_idx]
        self._labels[img_path.stem] = cls_id
        self._save_label(img_path, cls_id)
        self._update_list_item(self._cur_idx, cls_id)

        cls_name  = self._classes[cls_id] if cls_id < len(self._classes) else str(cls_id)
        self._viewer.set_label_overlay(cls_name, _cls_color(cls_id))
        labeled = sum(1 for p in self._img_files if p.stem in self._labels)
        self._lbl_status.setText(f"저장  {labeled}/{len(self._img_files)}")

        if self._chk_auto_next.isChecked():
            next_idx = (self._cur_idx + 1) % len(self._img_files)
            if next_idx != self._cur_idx:
                self._load_image(next_idx)

    def _save_current(self):
        """현재 이미지의 선택된 라벨을 명시적으로 저장 (기존 라벨도 덮어씀)"""
        if not self._img_files:
            return
        img_path = self._img_files[self._cur_idx]
        cls_id   = self._labels.get(img_path.stem)
        if cls_id is None:
            self._lbl_status.setText("저장할 라벨이 없습니다 — 클래스를 먼저 선택하세요")
            return
        self._save_label(img_path, cls_id)
        self._update_list_item(self._cur_idx, cls_id)
        labeled = sum(1 for p in self._img_files if p.stem in self._labels)
        self._lbl_status.setText(f"저장됨  {labeled}/{len(self._img_files)}")

        if self._chk_auto_next.isChecked():
            next_idx = (self._cur_idx + 1) % len(self._img_files)
            if next_idx != self._cur_idx:
                self._load_image(next_idx)

    # ── ROI ──────────────────────────────────────
    def _on_roi_toggle(self, checked: bool):
        if checked:
            self._viewer.set_mode(ImageViewer.MODE_ROI)
            self._btn_roi.setText("✂ ROI 설정 중…")
            self._btn_roi.setStyleSheet(
                "background:#1f6feb; color:white; border:none;")
        else:
            self._viewer.set_mode(ImageViewer.MODE_VIEW)
            self._btn_roi.setText("✂ ROI 설정")
            self._btn_roi.setStyleSheet("")

    def _on_roi_updated(self, roi: list[int]):
        self._roi = roi
        self._viewer.set_roi(roi)
        x, y, w, h = roi
        self._roi_label.setText(f"ROI: {w}×{h}  ({x},{y})")
        self._btn_roi.setChecked(False)

    def _clear_roi(self):
        self._roi = []
        self._viewer.set_roi([])
        self._roi_label.setText("ROI: 없음")

    # ── 폴더/이미지 ──────────────────────────────
    def _delete_current_image(self):
        if not self._img_files:
            return
        selected_rows = sorted(
            {idx.row() for idx in self._img_list.selectedIndexes()},
            reverse=True,
        )
        if not selected_rows:
            selected_rows = [self._cur_idx]

        n = len(selected_rows)
        reply = QMessageBox.question(
            self, "사진 삭제",
            f"{n}개 사진을 삭제하시겠습니까?\n(라벨 파일도 함께 삭제됩니다)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        first_row = selected_rows[-1]   # 가장 작은 인덱스 (정렬 역순이므로 마지막)
        for row in selected_rows:       # 큰 인덱스부터 삭제
            if not (0 <= row < len(self._img_files)):
                continue
            img_path = self._img_files[row]
            try:
                img_path.unlink(missing_ok=True)
                self._label_path(img_path).unlink(missing_ok=True)
            except Exception as e:
                QMessageBox.critical(self, "오류", f"삭제 실패:\n{e}")
                return
            self._img_files.pop(row)
            self._labels.pop(img_path.stem, None)
            self._img_list.takeItem(row)

        if not self._img_files:
            self._viewer.setText("이미지가 없습니다")
            self._viewer._pixmap_orig = None
            self._lbl_idx.setText("0 / 0")
            self._lbl_status.setText("")
            return

        next_idx = min(first_row, len(self._img_files) - 1)
        self._cur_idx = -1
        self._load_image(next_idx)

    def _open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택")
        if not d:
            return
        self._img_dir = Path(d)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self._img_files = sorted(
            p for p in self._img_dir.iterdir() if p.suffix.lower() in exts
        )
        self._labels = {}
        self._img_list.clear()

        for p in self._img_files:
            cls_id = self._read_label(p)
            if cls_id is not None:
                self._labels[p.stem] = cls_id
            item = QListWidgetItem(p.name)
            if cls_id is not None:
                item.setForeground(_cls_color(cls_id))
            self._img_list.addItem(item)

        if self._img_files:
            self._cur_idx = 0
            self._load_image(0)

    @staticmethod
    def _name_tokens(name: str) -> set[str]:
        """파일명/폴더명을 구분자(_·-·.·공백·,) 및 알파↔숫자 경계로 분리한 소문자 토큰 집합"""
        import re
        tokens = re.split(
            r'[_\-\.\s,]+|(?<=[a-zA-Z])(?=\d)|(?<=\d)(?=[a-zA-Z])',
            name.lower()
        )
        return {t for t in tokens if t}

    @staticmethod
    def _class_tokens(cls_name: str) -> set[str]:
        """
        클래스명을 구분자로 분리한 토큰 집합.
        구분자만 있거나 빈 경우 구분자 제거 후 전체 문자열을 단일 토큰으로 반환.
        예) 'ST' → {'st'}, 'S-' → {'s-', 's'}
        """
        import re
        lower = cls_name.lower()
        tokens = {t for t in re.split(r'[_\-\.\s,]+', lower) if t}
        # 구분자 완전 제거 버전도 추가 (S- → s)
        stripped = re.sub(r'[_\-\.\s,]+', '', lower)
        if stripped:
            tokens.add(stripped)
        return tokens

    def _auto_label_by_name(self):
        """
        UI 리스트에 올라온 아이템의 파일명 텍스트를 읽어
        등록된 클래스 이름과 토큰 매칭해 하나씩 라벨을 부여한다.
        이미 라벨된 항목은 건너뛴다.
        """
        if not self._classes or not self._img_list.count():
            self._lbl_status.setText("이미지를 먼저 불러오세요.")
            return

        lower_classes = [c.lower() for c in self._classes]
        total = self._img_list.count()
        auto_count = 0
        unmatched_count = 0

        for i in range(total):
            item = self._img_list.item(i)
            if item is None or i >= len(self._img_files):
                continue

            img_p = self._img_files[i]

            # 리스트 아이템 텍스트(파일명)에서 stem 추출
            filename_stem = Path(item.text()).stem

            matched_id: int | None = None
            stem_tokens = self._name_tokens(filename_stem)
            for cls_id, cls_name in enumerate(self._classes):
                # 클래스명 토큰과 파일명 토큰의 교집합으로 매칭
                if stem_tokens & self._class_tokens(cls_name):
                    matched_id = cls_id
                    break

            if matched_id is None:
                unmatched_count += 1
                continue

            # 기존 라벨 포함 덮어쓰기 (버튼을 명시적으로 누른 경우)
            self._labels[img_p.stem] = matched_id
            self._save_label(img_p, matched_id)
            item.setForeground(_cls_color(matched_id))
            auto_count += 1

        self._lbl_status.setText(
            f"자동 분류 완료: 적용 {auto_count}건 / 미매칭 {unmatched_count}건"
        )

    def _open_yaml(self):
        """yaml에서 클래스를 읽고, 이미지 폴더를 선택해 라벨링 세션 시작"""
        path, _ = QFileDialog.getOpenFileName(
            self, "dataset.yaml 선택", "", "YAML (*.yaml *.yml)"
        )
        if not path:
            return

        import re
        yaml_path = Path(path)
        try:
            text = yaml_path.read_text(encoding="utf-8")
        except Exception as e:
            QMessageBox.critical(self, "오류", f"yaml 읽기 실패:\n{e}")
            return

        # ── 클래스 이름 파싱 (여러 yaml 형식 지원) ──
        classes: list[str] = []
        try:
            import yaml as _yaml
            data = _yaml.safe_load(text)
            names = data.get("names", [])
            if isinstance(names, dict):
                classes = [names[k] for k in sorted(names.keys())]
            elif isinstance(names, list):
                classes = [str(n) for n in names]
        except Exception:
            pass

        if not classes:
            m2 = re.search(r"names\s*:\s*\[([^\]]*)\]", text, re.DOTALL)
            if m2:
                classes = [c.strip().strip("'\"")
                           for c in m2.group(1).split(",") if c.strip().strip("'\"")]
        if not classes:
            m3 = re.search(r"names\s*:\s*\n((?:\s+\d+\s*:.+\n?)+)", text)
            if m3:
                d = {}
                for line in m3.group(1).splitlines():
                    lm = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
                    if lm:
                        d[int(lm.group(1))] = lm.group(2).strip().strip("'\"")
                classes = [d[k] for k in sorted(d)]
        if not classes:
            m4 = re.search(r"names\s*:\s*\n((?:\s+-\s*.+\n?)+)", text)
            if m4:
                classes = [re.sub(r"^\s*-\s*", "", l).strip().strip("'\"")
                           for l in m4.group(1).splitlines() if l.strip().startswith("-")]

        if not classes:
            QMessageBox.warning(self, "경고", "yaml에서 클래스 이름을 읽을 수 없습니다.")
            return

        # ── source 힌트 읽기 (내보내기 시 기록된 원본 폴더) ──
        m_src = re.search(r"^source\s*:\s*(.+)$", text, re.MULTILINE)
        source_hint = m_src.group(1).strip() if m_src else ""
        # yaml path 필드도 후보로
        m_p = re.search(r"^path\s*:\s*(.+)$", text, re.MULTILINE)
        path_hint = m_p.group(1).strip() if m_p else ""

        # 시작 디렉터리 결정 (source → path → yaml 위치 순)
        start_dir = ""
        for hint in [source_hint, path_hint]:
            if hint:
                p = Path(hint)
                if not p.is_absolute():
                    p = (yaml_path.parent / p).resolve()
                if p.is_dir():
                    start_dir = str(p)
                    break
        if not start_dir:
            start_dir = str(yaml_path.parent)

        # ── 이미지 폴더 자동 탐지 ──
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        def _has_images(d: Path) -> bool:
            if not d.is_dir():
                return False
            return any(p.suffix.lower() in exts for p in d.rglob("*") if p.is_file())

        img_dir: Path | None = None
        candidates = []
        for hint in [source_hint, path_hint]:
            if hint:
                p = Path(hint)
                if not p.is_absolute():
                    p = (yaml_path.parent / p).resolve()
                candidates.append(p)
        # yaml 파일과 같은 폴더도 후보
        candidates.append(yaml_path.parent)

        for p in candidates:
            try:
                if _has_images(p):
                    img_dir = p
                    break
            except Exception:
                pass

        # 후보 중 아무것도 없으면 yaml parent를 일단 사용 (이미지 없으면 나중에 경고)
        if img_dir is None:
            for p in candidates:
                if p.is_dir():
                    img_dir = p
                    break

        # 그래도 없으면 수동 선택
        if img_dir is None:
            chosen = QFileDialog.getExistingDirectory(
                self, "이미지 폴더 선택", start_dir
            )
            if not chosen:
                return
            img_dir = Path(chosen)
        cls_lower_map = {c.lower(): i for i, c in enumerate(classes)}
        img_files: list[Path] = []
        folder_labels: dict[str, int] = {}

        for img_p in sorted(img_dir.rglob("*")):
            if not img_p.is_file() or img_p.suffix.lower() not in exts:
                continue
            img_files.append(img_p)
            # 조상 디렉터리 중 클래스명과 일치하는 것이 있으면 라벨 적용
            for parent in img_p.parents:
                cls_id = cls_lower_map.get(parent.name.lower())
                if cls_id is not None:
                    folder_labels[img_p.stem] = cls_id
                    break
                if parent == img_dir:
                    break

        if not img_files:
            QMessageBox.warning(self, "경고", "선택한 폴더에서 이미지를 찾을 수 없습니다.")
            return

        # .txt 사이드카 우선
        labels: dict[str, int] = dict(folder_labels)
        for img_p in img_files:
            txt = img_p.with_suffix(".txt")
            if txt.exists():
                try:
                    labels[img_p.stem] = int(txt.read_text().strip())
                except Exception:
                    pass

        # 페이지 상태 업데이트
        self._img_dir    = img_dir
        self._img_files  = img_files
        self._classes    = classes
        self._labels     = labels
        self._refresh_class_buttons()

        self._img_list.clear()
        for img_p in img_files:
            item = QListWidgetItem(img_p.name)
            item.setToolTip(str(img_p))   # 전체 경로를 툴팁으로
            cls_id = labels.get(img_p.stem)
            if cls_id is not None:
                item.setForeground(_cls_color(cls_id))
            self._img_list.addItem(item)

        labeled = sum(1 for p in img_files if p.stem in labels)
        self._lbl_status.setText(
            f"yaml 로드 완료  {labeled}/{len(img_files)}개 라벨됨"
        )
        self._cur_idx = 0
        self._load_image(0)

    def _load_image(self, idx: int):
        if not self._img_files or not (0 <= idx < len(self._img_files)):
            return
        self._cur_idx = idx
        self._img_list.blockSignals(True)
        self._img_list.setCurrentRow(idx)
        self._img_list.blockSignals(False)
        self._lbl_idx.setText(f"{idx + 1} / {len(self._img_files)}")

        img_path = self._img_files[idx]
        cls_id   = self._labels.get(img_path.stem)
        label_text  = (self._classes[cls_id]
                       if cls_id is not None and cls_id < len(self._classes)
                       else "")
        label_color = _cls_color(cls_id) if cls_id is not None else QColor(80, 200, 80)

        self._viewer.load_image(img_path, label_text, label_color)
        self._viewer.set_roi(self._roi)
        self._viewer.setFocus()

    def _prev_image(self):
        if self._img_files:
            self._load_image((self._cur_idx - 1) % len(self._img_files))

    def _next_image(self):
        if self._img_files:
            self._load_image((self._cur_idx + 1) % len(self._img_files))

    def _on_list_row_changed(self, row: int):
        if row >= 0 and row != self._cur_idx:
            self._load_image(row)

    # ── 라벨 파일 입출력 ─────────────────────────
    def _label_path(self, img_path: Path) -> Path:
        return img_path.with_suffix(".txt")

    def _save_label(self, img_path: Path, cls_id: int):
        self._label_path(img_path).write_text(str(cls_id))

    def _read_label(self, img_path: Path) -> Optional[int]:
        lbl = self._label_path(img_path)
        if not lbl.exists():
            return None
        try:
            return int(lbl.read_text().strip())
        except Exception:
            return None

    def _update_list_item(self, idx: int, cls_id: int):
        item = self._img_list.item(idx)
        if item:
            item.setForeground(_cls_color(cls_id))

    # ── 키보드 단축키 ────────────────────────────
    def keyPressEvent(self, e):
        if Qt.Key_1 <= e.key() <= Qt.Key_9:
            idx = e.key() - Qt.Key_1
            if idx < len(self._classes):
                self._assign_label(idx)
        elif e.key() == Qt.Key_Left:
            self._prev_image()
        elif e.key() == Qt.Key_Right:
            self._next_image()
        else:
            super().keyPressEvent(e)

    # ── 데이터셋 내보내기 ────────────────────────
    def _export_dataset(self):
        if not self._img_files:
            QMessageBox.warning(self, "경고", "이미지 폴더를 먼저 열어주세요.")
            return
        labeled = [(p, self._labels[p.stem]) for p in self._img_files
                   if p.stem in self._labels]
        if not labeled:
            QMessageBox.warning(self, "경고", "라벨링된 이미지가 없습니다.")
            return

        out = QFileDialog.getExistingDirectory(self, "출력 폴더 선택")
        if not out:
            return
        out_dir = Path(out)

        # 기존 데이터셋 폴더 존재 여부 확인
        existing = [d for d in (out_dir / "train", out_dir / "val")
                    if d.exists()]
        if existing:
            reply = QMessageBox.question(
                self, "폴더가 이미 존재합니다",
                f"'{out_dir.name}' 안에 기존 train/val 폴더가 있습니다.\n"
                "덮어쓰시겠습니까?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            for d in existing:
                shutil.rmtree(d)

        use_roi = len(self._roi) == 4
        if use_roi:
            import cv2
            rx, ry, rw, rh = [int(v) for v in self._roi]

        import random
        random.shuffle(labeled)
        val_ratio = 0.2
        n_val     = max(1, int(len(labeled) * val_ratio))
        splits    = {"val": labeled[:n_val], "train": labeled[n_val:]}

        for split, pairs in splits.items():
            for img_p, cls_id in pairs:
                cls_name = (self._classes[cls_id]
                            if cls_id < len(self._classes) else str(cls_id))
                dest = out_dir / split / cls_name
                dest.mkdir(parents=True, exist_ok=True)
                dest_path = dest / img_p.name

                if use_roi:
                    # ROI 크롭 후 저장
                    img = _cv2_imread(img_p)
                    if img is not None:
                        crop = img[ry:ry + rh, rx:rx + rw]
                        cv2.imwrite(str(dest_path), crop)
                    else:
                        shutil.copy2(img_p, dest_path)
                else:
                    shutil.copy2(img_p, dest_path)

        roi_note = (f"\nROI 크롭 적용: {rw}×{rh} px ({rx},{ry})"
                    if use_roi else "\nROI 없음 — 전체 이미지 저장")

        src_dir = str(self._img_dir.resolve()) if self._img_dir else ""
        yaml_lines = [
            f"path: {out_dir.resolve()}",
            "train: train",
            "val:   val",
            "",
            f"nc: {len(self._classes)}",
            f"names: {self._classes}",
            "",
            f"# 원본 이미지 폴더 (라벨링 작업 경로)",
            f"source: {src_dir}",
        ]
        (out_dir / "dataset.yaml").write_text("\n".join(yaml_lines))

        n_train = len(labeled) - n_val
        QMessageBox.information(
            self, "내보내기 완료",
            f"train: {n_train}장  /  val: {n_val}장"
            f"{roi_note}\n\n"
            f"dataset.yaml → {out_dir / 'dataset.yaml'}"
        )
