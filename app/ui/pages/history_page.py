"""
app/ui/pages/history_page.py
검사 이력 조회 — DB 모드 + 파일시스템 모드 (가변형 파일명 파싱)
"""
from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QFileDialog,
)
from PySide6.QtCore import Qt, QDate
from PySide6.QtGui import QColor

from app.database.repository import InspectionRepository
from app.core.filename_template import (
    pattern_to_regex, humanize_ts,
)
from app.ui._ui_loader import load_ui

_UI_PATH = Path(__file__).parent / "history_page.ui"

logger = logging.getLogger(__name__)


class HistoryPage(QWidget):
    def __init__(self, repository: InspectionRepository, parent=None):
        super().__init__(parent)
        self.repository = repository
        # MainWindow가 차종 전환 시 주입 — 저장 경로/패턴이 여기서 나옴
        self._judgement = None
        self._build_ui()

    # 외부 주입 훅
    def set_judgement(self, judgement) -> None:
        self._judgement = judgement
        if judgement is not None:
            save_dir = getattr(judgement, "save_dir", "") or ""
            pattern = getattr(judgement, "filename_pattern", "") or ""
            if save_dir and not self._fs_dir.text().strip():
                self._fs_dir.setText(save_dir)
            if pattern and not self._fs_pattern.text().strip():
                self._fs_pattern.setText(pattern)

    # ─────────────────────────────────────────
    # UI
    # ─────────────────────────────────────────
    def _build_ui(self):
        load_ui(self, _UI_PATH)

        # _mode_combo에 userData 주입 (Qt Designer는 userData 미지원)
        self._mode_combo.clear()
        self._mode_combo.addItem("DB 이력", "db")
        self._mode_combo.addItem("파일 폴더", "fs")

        # 날짜 초기값
        self._date_from.setDate(QDate.currentDate().addDays(-7))
        self._date_to.setDate(QDate.currentDate())

        # 신호 연결
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._btn_search.clicked.connect(self._do_search)
        self._btn_excel.clicked.connect(self._export_excel)
        self.btn_fs_browse.clicked.connect(self._browse_fs_dir)

        self._apply_db_columns()

    # ─────────────────────────────────────────
    # 모드 / 컬럼
    # ─────────────────────────────────────────
    def _on_mode_changed(self, _idx: int):
        mode = self._mode_combo.currentData()
        self._fs_row.setVisible(mode == "fs")
        if mode == "fs":
            self._apply_fs_columns()
        else:
            self._apply_db_columns()
        self._table.setRowCount(0)
        self._lbl_summary.setText("")

    def _apply_db_columns(self) -> None:
        self._table.setColumnCount(9)
        self._table.setHorizontalHeaderLabels([
            "시간", "레시피", "차량 ID", "결과",
            "측정값 요약", "OCR", "NG 원인", "처리시간(ms)", "이미지"
        ])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)

    def _apply_fs_columns(self) -> None:
        self._table.setColumnCount(6)
        self._table.setHorizontalHeaderLabels([
            "시간", "차대번호", "결과", "옵션", "파일명", "경로",
        ])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)

    def _browse_fs_dir(self):
        start = self._fs_dir.text().strip() or str(Path.home())
        d = QFileDialog.getExistingDirectory(self, "검사 결과 폴더", start)
        if d:
            self._fs_dir.setText(d)

    # ─────────────────────────────────────────
    # 조회 디스패처
    # ─────────────────────────────────────────
    def _do_search(self):
        if self._mode_combo.currentData() == "fs":
            self._do_fs_search()
        else:
            self._do_db_search()

    def _do_db_search(self):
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
        self._populate_db_table(records)

        total = len(records)
        ok_cnt = sum(1 for r in records if r["final_result"] == "OK")
        ng_cnt = total - ok_cnt
        rate = ok_cnt / total * 100 if total else 0
        self._lbl_summary.setText(
            f"총 {total}건  |  OK {ok_cnt}  NG {ng_cnt}  |  양품률 {rate:.1f}%"
        )

    def _do_fs_search(self):
        save_dir = self._fs_dir.text().strip()
        pattern = self._fs_pattern.text().strip()
        if not save_dir:
            self._lbl_summary.setText("폴더 경로를 지정하세요.")
            return
        if not pattern:
            self._lbl_summary.setText("파일명 패턴을 지정하세요.")
            return

        start_d = self._date_from.date().toPython()
        end_d   = self._date_to.date().toPython()
        result_f = self._result_filter.currentText()
        vehicle_f = (self._vehicle_filter.text().strip() or "").lower()

        rx = pattern_to_regex(pattern)
        root = Path(save_dir)
        if not root.is_dir():
            self._lbl_summary.setText(f"폴더 없음: {save_dir}")
            return

        rows: list[dict] = []
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        for p in sorted(root.iterdir()):
            if p.suffix.lower() not in exts:
                continue
            m = rx.match(p.name)
            tokens: dict = {}
            if m:
                tokens = m.groupdict()
            # 사이드카 JSON 이 있으면 우선 사용
            side = p.with_suffix(".json")
            sidecar: dict = {}
            if side.is_file():
                try:
                    sidecar = json.loads(side.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning(f"사이드카 파싱 실패 {side}: {e}")

            merged = {**tokens, **(sidecar.get("tokens") or {})}
            vehicle_id = merged.get("vehicle_id") or sidecar.get("vehicle_id") or ""
            result = merged.get("result") or sidecar.get("final_result") or ""
            options = merged.get("options") or sidecar.get("options") or ""
            ts_raw = merged.get("ts") or ""
            mtime_dt = datetime.fromtimestamp(p.stat().st_mtime)

            # 날짜 필터
            row_date = mtime_dt.date()
            if ts_raw and len(ts_raw) >= 8:
                try:
                    row_date = datetime.strptime(ts_raw[:8], "%Y%m%d").date()
                except Exception:
                    pass
            if row_date < start_d or row_date > end_d:
                continue

            # 결과 필터
            if result_f != "전체" and result and result.upper() != result_f:
                continue
            if result_f != "전체" and not result:
                continue

            # 차대번호 필터
            if vehicle_f and vehicle_f not in vehicle_id.lower():
                continue

            rows.append({
                "time_disp": humanize_ts(ts_raw) if ts_raw
                             else mtime_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "vehicle_id": vehicle_id,
                "result": result,
                "options": options,
                "filename": p.name,
                "path": str(p),
            })

        self._populate_fs_table(rows)
        total = len(rows)
        ok_cnt = sum(1 for r in rows if r["result"] == "OK")
        ng_cnt = sum(1 for r in rows if r["result"] == "NG")
        self._lbl_summary.setText(
            f"총 {total}건  |  OK {ok_cnt}  NG {ng_cnt}  |  {save_dir}"
        )

    # ─────────────────────────────────────────
    # 테이블 채우기
    # ─────────────────────────────────────────
    def _populate_db_table(self, records: list[dict]):
        self._table.setRowCount(0)
        for rec in records:
            r = self._table.rowCount()
            self._table.insertRow(r)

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

    def _populate_fs_table(self, rows: list[dict]):
        self._table.setRowCount(0)
        for rec in rows:
            r = self._table.rowCount()
            self._table.insertRow(r)
            cells = [
                rec["time_disp"],
                rec["vehicle_id"],
                rec["result"],
                rec["options"],
                rec["filename"],
                rec["path"],
            ]
            for c, val in enumerate(cells):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
                if c == 2:
                    if val == "OK":
                        item.setForeground(QColor("#5bc87a"))
                    elif val == "NG":
                        item.setForeground(QColor("#d94040"))
                self._table.setItem(r, c, item)

    # ─────────────────────────────────────────
    # Excel 출력
    # ─────────────────────────────────────────
    def _export_excel(self):
        try:
            import openpyxl
            from app.core.last_dir import save_file
            path, _ = save_file(
                self, "Excel 저장", "history_export_excel",
                "Excel (*.xlsx)", "history_export.xlsx"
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
