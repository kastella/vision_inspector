"""
app/ui/pages/history_page.py
검사 이력 조회 + SPC 차트
"""
from __future__ import annotations
from datetime import datetime
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QLabel, QPushButton, QComboBox,
    QDateEdit, QLineEdit, QHeaderView
)
from PySide6.QtCore import Qt, QDate
from PySide6.QtGui import QColor
from app.database.repository import InspectionRepository


class HistoryPage(QWidget):
    def __init__(self, repository: InspectionRepository, parent=None):
        super().__init__(parent)
        self.repository = repository
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # 필터 행
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)

        filter_row.addWidget(QLabel("기간:"))
        self._date_from = QDateEdit()
        self._date_from.setDate(QDate.currentDate().addDays(-7))
        self._date_from.setCalendarPopup(True)
        self._date_to = QDateEdit()
        self._date_to.setDate(QDate.currentDate())
        self._date_to.setCalendarPopup(True)
        filter_row.addWidget(self._date_from)
        filter_row.addWidget(QLabel("~"))
        filter_row.addWidget(self._date_to)

        filter_row.addSpacing(8)
        filter_row.addWidget(QLabel("결과:"))
        self._result_filter = QComboBox()
        self._result_filter.addItems(["전체", "OK", "NG"])
        self._result_filter.setFixedWidth(80)
        filter_row.addWidget(self._result_filter)

        filter_row.addSpacing(8)
        filter_row.addWidget(QLabel("차량 ID:"))
        self._vehicle_filter = QLineEdit()
        self._vehicle_filter.setPlaceholderText("검색...")
        self._vehicle_filter.setFixedWidth(120)
        filter_row.addWidget(self._vehicle_filter)

        self._btn_search = QPushButton("조회")
        self._btn_search.setFixedWidth(70)
        filter_row.addWidget(self._btn_search)

        filter_row.addStretch()
        self._btn_excel = QPushButton("Excel 출력")
        self._btn_spc = QPushButton("SPC 차트")
        filter_row.addWidget(self._btn_excel)
        filter_row.addWidget(self._btn_spc)
        layout.addLayout(filter_row)

        # 집계 라벨
        self._lbl_summary = QLabel("")
        self._lbl_summary.setStyleSheet("color:#888; font-size:12px;")
        layout.addWidget(self._lbl_summary)

        # 결과 테이블
        self._table = QTableWidget()
        self._table.setColumnCount(9)
        self._table.setHorizontalHeaderLabels([
            "시간", "레시피", "차량 ID", "결과",
            "측정값 요약", "OCR", "NG 원인", "처리시간(ms)", "이미지"
        ])
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self._table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.Stretch
        )
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        layout.addWidget(self._table)

        self._btn_search.clicked.connect(self._do_search)
        self._btn_excel.clicked.connect(self._export_excel)

    def _do_search(self):
        start = datetime.combine(
            self._date_from.date().toPython(), datetime.min.time()
        )
        end = datetime.combine(
            self._date_to.date().toPython(), datetime.max.time()
        )
        result_f = self._result_filter.currentText()
        if result_f == "전체":
            result_f = None
        vehicle_f = self._vehicle_filter.text().strip() or None

        records = self.repository.query(
            start_dt=start, end_dt=end,
            result_filter=result_f,
            vehicle_id=vehicle_f,
        )
        self._populate_table(records)

        total = len(records)
        ok_cnt = sum(1 for r in records if r["final_result"] == "OK")
        ng_cnt = total - ok_cnt
        rate = ok_cnt / total * 100 if total else 0
        self._lbl_summary.setText(
            f"총 {total}건  |  OK {ok_cnt}  NG {ng_cnt}  |  양품률 {rate:.1f}%"
        )

    def _populate_table(self, records: list[dict]):
        self._table.setRowCount(0)
        for rec in records:
            r = self._table.rowCount()
            self._table.insertRow(r)

            # 측정값 요약
            spc_summary = "  ".join(
                f"{v['id']}:{v['value_mm']:.2f}"
                for v in rec.get("spc_variables", [])
            )

            cells = [
                rec["timestamp"],
                rec["recipe_name"],
                rec["vehicle_id"],
                rec["final_result"],
                spc_summary,
                rec["ocr_text"],
                " | ".join(rec.get("ng_reasons", [])),
                f"{rec['total_ms']:.1f}",
                "🖼" if rec["image_path"] else "",
            ]
            for c, val in enumerate(cells):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
                if c == 3:
                    if val == "OK":
                        item.setForeground(QColor("#5bc87a"))
                    else:
                        item.setForeground(QColor("#d94040"))
                self._table.setItem(r, c, item)

    def _export_excel(self):
        try:
            import openpyxl
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getSaveFileName(
                self, "Excel 저장", "history_export.xlsx",
                "Excel (*.xlsx)"
            )
            if not path:
                return
            wb = openpyxl.Workbook()
            ws = wb.active
            headers = []
            for c in range(self._table.columnCount()):
                headers.append(
                    self._table.horizontalHeaderItem(c).text()
                )
            ws.append(headers)
            for r in range(self._table.rowCount()):
                row_data = []
                for c in range(self._table.columnCount()):
                    item = self._table.item(r, c)
                    row_data.append(item.text() if item else "")
                ws.append(row_data)
            wb.save(path)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "오류", str(e))
