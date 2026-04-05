"""
app/ui/pages/dl_page.py
딥러닝 탭 — 라벨링 / 학습 / 수동검사 서브탭 컨테이너
"""
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTabWidget
from app.ui.pages.labeling_page import LabelingPage
from app.ui.pages.training_page import TrainingPage
from app.ui.pages.manual_inspect_page import ManualInspectPage


class DLPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        tabs = QTabWidget()
        tabs.setDocumentMode(True)

        self.labeling_page       = LabelingPage()
        self.training_page       = TrainingPage()
        self.manual_inspect_page = ManualInspectPage()

        tabs.addTab(self.labeling_page,       "  라벨링  ")
        tabs.addTab(self.training_page,       "  학습  ")
        tabs.addTab(self.manual_inspect_page, "  수동 검사  ")

        lay.addWidget(tabs)

    def load_recipe(self, recipe):
        self.manual_inspect_page.load_recipe(recipe)
