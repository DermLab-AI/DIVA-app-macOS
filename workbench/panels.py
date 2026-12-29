"""The right-hand tool panel: the Label, Train, Explore and Review tabs (each in its own module)."""

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from . import motion
from .explore_tab import ExploreTab
from .label_tab import LabelTab
from .review_tab import ReviewTab
from .train_tab import TrainTab


class ToolPanel(QWidget):
    """Right-hand panel: Label, Train, Explore and Review tabs."""

    MIN_WIDTH = 250

    def minimumSizeHint(self):
        base = super().minimumSizeHint()      # the widest page's contents (widgets.Page), never less than MIN_WIDTH
        return QSize(max(base.width(), self.MIN_WIDTH), base.height())

    def __init__(self):
        super().__init__()
        self.setObjectName("sidePanel")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("rightTabs")
        self.tabs.setTabBar(motion.AnimatedTabBar())
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.tabBar().setExpanding(False)   # the tab bar spaces labels evenly itself
        self.tabs.tabBar().setUsesScrollButtons(False)
        self.annotate = LabelTab()
        self.ai = TrainTab()
        self.results = ReviewTab()
        self.explore = ExploreTab()
        tips = {"Label": "Draw tissue areas and label cells",
                "Train": "Train, save and run AI models",
                "Review": "Review results from analysis runs",
                "Explore": "Find patterns in your slides with AI, and ask the assistant"}
        for w, name in ((self.annotate, "Label"), (self.ai, "Train"), (self.explore, "Explore"),
                        (self.results, "Review")):
            i = self.tabs.addTab(w, name)
            self.tabs.setTabToolTip(i, tips[name])
        v.addWidget(self.tabs)
