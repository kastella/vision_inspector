"""
app/ui/pages/vehicle_type_page.py
차종 관리 탭 — 추가/삭제/편집 (검사 설정은 다른 탭에서 처리)
"""
from __future__ import annotations
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QListWidget, QListWidgetItem,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QFrame, QSplitter, QMessageBox, QAbstractItemView,
)

from app.core.vehicle_type import VehicleType, VehicleTypeRepository, VehicleContext


class VehicleTypePage(QWidget):
    """
    Signals:
        vehicle_selected(VehicleType):   목록에서 차종 선택 시
        vehicle_type_switch_requested(str): '이 차종으로 검사' 버튼 클릭 시 (vt_id)
    """
    vehicle_selected              = Signal(object)  # VehicleType
    vehicle_type_switch_requested = Signal(str)     # vt_id

    def __init__(self, parent=None):
        super().__init__(parent)
        self._repo = VehicleTypeRepository()
        self._current_id: str = ""
        self._build_ui()
        self._refresh_list()

    # ── UI ───────────────────────────────────────
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([300, 900])
        root.addWidget(splitter)

    def _build_left(self) -> QWidget:
        w = QWidget()
        w.setMaximumWidth(320)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 8, 12)
        lay.setSpacing(6)

        lbl = QLabel("차종 목록")
        lbl.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        lay.addWidget(lbl)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._list.setStyleSheet(
            "QListWidget{border:1px solid #333; border-radius:4px;}"
            "QListWidget::item{padding:8px 12px; font-size:13px;}"
            "QListWidget::item:selected{background:#2a2a3a; color:#aaa9fc;}"
        )
        self._list.currentRowChanged.connect(self._on_row_changed)
        lay.addWidget(self._list, stretch=1)

        btn_row = QHBoxLayout()
        btn_add = QPushButton("+ 추가")
        btn_add.clicked.connect(self._add_vehicle)
        btn_del = QPushButton("삭제")
        btn_del.clicked.connect(self._delete_vehicle)
        btn_row.addWidget(btn_add)
        btn_row.addWidget(btn_del)
        lay.addLayout(btn_row)

        return w

    def _build_right(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lbl = QLabel("차종 상세")
        lbl.setStyleSheet("font-size:13px; font-weight:600; color:#c9d1d9;")
        lay.addWidget(lbl)

        detail = QFrame()
        detail.setFrameShape(QFrame.StyledPanel)
        form = QFormLayout(detail)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self._edit_name       = QLineEdit()
        self._edit_name.setPlaceholderText("예: 그랜저 IG 2.5 가솔린")
        self._edit_vin_prefix = QLineEdit()
        self._edit_vin_prefix.setPlaceholderText("예: KMHXX  (VIN 앞자리 자동 매칭)")
        self._edit_vin_prefix.setMaxLength(20)
        self._edit_desc = QLineEdit()
        self._edit_desc.setPlaceholderText("설명 (선택)")

        form.addRow("차종명:",     self._edit_name)
        form.addRow("VIN 접두사:", self._edit_vin_prefix)
        form.addRow("설명:",       self._edit_desc)
        lay.addWidget(detail)

        # 사양 key-value 테이블
        specs_lbl = QLabel("사양 항목")
        specs_lbl.setStyleSheet("font-size:12px; font-weight:600; color:#c9d1d9;")
        lay.addWidget(specs_lbl)

        self._specs_table = QTableWidget(0, 2)
        self._specs_table.setHorizontalHeaderLabels(["항목", "값"])
        self._specs_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._specs_table.setFixedHeight(150)
        self._specs_table.setSelectionBehavior(QAbstractItemView.SelectRows)

        spec_btn_row = QHBoxLayout()
        btn_spec_add = QPushButton("+ 행 추가")
        btn_spec_del = QPushButton("행 삭제")
        btn_spec_add.setFixedHeight(26)
        btn_spec_del.setFixedHeight(26)
        btn_spec_add.clicked.connect(self._spec_add_row)
        btn_spec_del.clicked.connect(self._spec_del_row)
        spec_btn_row.addWidget(btn_spec_add)
        spec_btn_row.addWidget(btn_spec_del)
        spec_btn_row.addStretch()

        lay.addWidget(self._specs_table)
        lay.addLayout(spec_btn_row)

        hint = QLabel(
            "카메라·툴·측정 설정은 우측 탭(카메라 / 검사 설정 / 측정/캘리퍼)에서 편집하세요."
        )
        hint.setStyleSheet("font-size:11px; color:#555;")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch()

        # 액션 버튼
        action_row = QHBoxLayout()
        btn_apply = QPushButton("저장")
        btn_apply.setStyleSheet(
            "background:#1e3a1e; color:#6fcf6f; font-weight:600; padding:5px 18px;"
        )
        btn_apply.clicked.connect(self._apply)
        self._btn_inspect = QPushButton("▶  이 차종으로 검사 시작")
        self._btn_inspect.setStyleSheet(
            "background:#2a5298; color:white; font-weight:bold;"
            "border-radius:6px; padding:6px 16px;"
        )
        self._btn_inspect.clicked.connect(self._start_inspect)
        action_row.addStretch()
        action_row.addWidget(btn_apply)
        action_row.addWidget(self._btn_inspect)
        lay.addLayout(action_row)

        return w

    # ── 목록 ─────────────────────────────────────
    def _refresh_list(self):
        self._list.blockSignals(True)
        self._list.clear()
        for vt in self._repo.all:
            item = QListWidgetItem(vt.name or vt.id)
            item.setData(Qt.UserRole, vt.id)
            self._list.addItem(item)
        self._list.blockSignals(False)
        if self._repo.all:
            self._list.setCurrentRow(0)
            self._on_row_changed(0)

    def _on_row_changed(self, row: int):
        if not (0 <= row < len(self._repo.all)):
            return
        vt = self._repo.all[row]
        self._current_id = vt.id
        self._edit_name.setText(vt.name)
        self._edit_vin_prefix.setText(vt.vin_prefix)
        self._edit_desc.setText(vt.description)
        self._load_specs(vt.specs)
        VehicleContext.instance().set_vehicle_type(vt)
        self.vehicle_selected.emit(vt)

    # ── CRUD ─────────────────────────────────────
    def _add_vehicle(self):
        vt = VehicleType(name="새 차종")
        self._repo.add(vt)
        self._refresh_list()
        self._list.setCurrentRow(len(self._repo.all) - 1)

    def _delete_vehicle(self):
        rows = sorted(
            {idx.row() for idx in self._list.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            rows = [self._list.currentRow()]
        rows = [r for r in rows if 0 <= r < len(self._repo.all)]
        if not rows:
            return
        names = ", ".join(self._repo.all[r].name for r in sorted(rows))
        if QMessageBox.question(
            self, "삭제 확인",
            f"'{names}' 차종을 삭제하시겠습니까?",
            QMessageBox.Yes | QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        for row in rows:
            self._repo.remove(self._repo.all[row].id)
        self._current_id = ""
        self._refresh_list()

    def _apply(self):
        if not self._current_id:
            return
        vt = self._repo.get(self._current_id)
        if vt is None:
            return
        vt.name        = self._edit_name.text().strip() or vt.id
        vt.vin_prefix  = self._edit_vin_prefix.text().strip()
        vt.description = self._edit_desc.text().strip()
        vt.specs       = self._read_specs()
        self._repo.update(vt)
        VehicleContext.instance().set_vehicle_type(vt)
        self._refresh_list()
        QMessageBox.information(self, "저장 완료", f"'{vt.name}' 차종이 저장되었습니다.")
        for i, v in enumerate(self._repo.all):
            if v.id == self._current_id:
                self._list.setCurrentRow(i)
                break

    def _start_inspect(self):
        if self._current_id:
            self.vehicle_type_switch_requested.emit(self._current_id)

    # ── 사양 테이블 ──────────────────────────────
    def _load_specs(self, specs: dict):
        self._specs_table.setRowCount(0)
        for k, v in specs.items():
            r = self._specs_table.rowCount()
            self._specs_table.insertRow(r)
            self._specs_table.setItem(r, 0, QTableWidgetItem(str(k)))
            self._specs_table.setItem(r, 1, QTableWidgetItem(str(v)))

    def _read_specs(self) -> dict:
        specs = {}
        for r in range(self._specs_table.rowCount()):
            k_item = self._specs_table.item(r, 0)
            v_item = self._specs_table.item(r, 1)
            k = k_item.text().strip() if k_item else ""
            v = v_item.text().strip() if v_item else ""
            if k:
                specs[k] = v
        return specs

    def _spec_add_row(self):
        r = self._specs_table.rowCount()
        self._specs_table.insertRow(r)

    def _spec_del_row(self):
        row = self._specs_table.currentRow()
        if row >= 0:
            self._specs_table.removeRow(row)

    # ── 외부 API ─────────────────────────────────
    def select_by_vin(self, vin: str):
        vt = self._repo.find_by_vin(vin)
        if vt is None:
            return
        for i, v in enumerate(self._repo.all):
            if v.id == vt.id:
                self._list.setCurrentRow(i)
                break
        self.vehicle_type_switch_requested.emit(vt.id)

    def reload_repo(self):
        """외부에서 저장 후 목록 갱신 시 호출."""
        self._repo.load()
        self._refresh_list()
