"""Design system: color tokens, type, spacing, and the Qt stylesheet.

Everything visual is defined here. Spacing follows a 4 px grid; sizes in the
stylesheet are in px so they stay exact.
"""
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

# Two themes with the same token names: dark (plum accent, the default) and light (gold accent).
# The values below are the dark theme's; LIGHT overrides every one of them. Read them as `theme.NAME` at the
# moment of use (paint time), never copied into a module constant, so a theme switch reaches them.
# A token's role is the same in both themes: ACCENT_BRIGHT is "the accent for thin lines and small marks",
# which is a light plum on the dark theme and a dark ochre on the light one.
DARK = dict(
    # ---- surfaces, darkest -> lightest
    BG_DEEP="#030304",        # status bar, menu bar
    CANVAS="#030304",         # the viewer around the slide
    BG="#060607",             # top bar, window background
    BG_PANEL="#09090b",       # side panels
    BG_RAISED="#111114",      # inputs, tiles, popups
    BG_HOVER="#26282e",       # anything under the pointer: 1.35:1 on the panels
    ROW="#0e0e11",            # table rows, alternating with ROW_ALT
    ROW_ALT="#15161a",
    ROW_HOVER="#292b32",
    GRID="#2f3138",           # a table's lines between rows and columns
    BORDER="#26282d",         # hairline dividers (1.35:1 on the panels)
    BORDER_STRONG="#363940",
    TABLE_HEAD="#111114",     # a data table's header band
    INPUT_EDGE="#454850",     # a text field's or dropdown's edge at rest
    BUTTON_EDGE="#4a4d56",    # a button's edge at rest
    BORDER_HOVER="#747983",   # a button's edge under the pointer
    CONTROL_EDGE="#646973",   # check box and radio outlines (3.4:1)
    CONTROL_EDGE_HOVER="#858a94",
    SCROLL="#3a3d44",         # scroll bar handles
    SCROLL_HOVER="#4a4e57",
    REST_FILL="#5c6069",      # the tucked-away panel button: a solid gray that reads against panel and toolbar
    SHEEN="#14ffffff",        # a faint light line on raised painted things (#AARRGGBB)
    # ---- text
    TEXT="#e7e8eb",
    TEXT_DIM="#9a9ea7",       # 7.4:1 on the panels
    TEXT_FAINT="#8b8f98",     # 6.1:1 on the panels, 4.5:1 under the pointer (BG_HOVER)
    TEXT_OFF="#585c65",       # disabled things (exempt from contrast rules, and meant to look off)
    HANDLE_HOVER="#ffffff",   # a slider's handle under the pointer
    # ---- accent: the logo's plum
    ACCENT="#6c5191",         # fills: primary buttons, checked boxes (3.05:1 on the panels, white text 6.3:1)
    ACCENT_HOVER="#7b60a3",
    ACCENT_PRESSED="#584276",  # a checked primary button
    ACCENT_OFF="#231b30",     # a disabled primary button
    ACCENT_OFF_TEXT="rgba(255, 255, 255, 90)",
    ACCENT_BRIGHT="#a287cc",  # thin lines and small marks
    ACCENT_SOFT="#322647",    # soft fills: checked buttons, accent badges
    ACCENT_TINT="rgba(162, 135, 204, 40)",   # the zoom box's fill
    SELECTED="#4a3868",       # a selected row or menu entry (its only mark): a tint, 2:1 on the panels
    SELECTED_TEXT="#f4f2f6",  # text on it (9:1); second lines and states use it too, dimmer grays are lost there
    TAB_FILL="#33264a",       # the active tab (Label, Train, ...): a deep plum, open at the bottom, with
    TAB_LINE="#a287cc",       # a light plum outline
    DOC_TAB="#2a2c32",        # the open slide's tab above the viewer: a lighter gray, rounded on top
    DOC_TAB_HOVER="#1b1c20",  # another slide's tab under the pointer
    ACCENT_TEXT="#ffffff",    # text and checkmarks on an ACCENT fill
    # ---- floating toolbars
    HUD_BG="#0c0d0f",         # fully opaque
    HUD_LINE="#30323a",       # their 1 px border
    HUD_SEP="rgba(255, 255, 255, 24)",
    TOOL_ON="#b79be0",        # the selected tool's icon: brighter than ACCENT_BRIGHT
    TOOL_ON_BG="rgba(162, 135, 204, 84)",    # and its fill
    TOGGLE_ON="#3b3e46",      # a switched-on toolbar toggle: gray, a step past BG_HOVER so on and hover differ
    OVER_ROW="rgba(255, 255, 255, 40)",      # a small button under the pointer on a row or tab that is itself lit
    ICC_ON="#3fdc6c",         # the color-profile button when the profile is in use: hard to miss
    ICC_ON_BG="rgba(63, 220, 108, 70)",
    LEVELS_ON_BG="rgba(217, 164, 65, 70)",
    # ---- status
    OK="#5fb37f",
    OK_SOFT="#12201a",
    WARN="#d9a441",
    WARN_SOFT="#251d0e",
    WARN_TINT="rgba(217, 164, 65, 22)",
    ERROR="#ef6461",          # the one red for "something went wrong"
    ERROR_SOFT="#3a2224",
)

LIGHT = dict(
    BG_DEEP="#e3e5e9",
    CANVAS="#cbced3",         # a neutral mid gray, so the white glass of the slide reads as the slide
    BG="#eceef1",
    BG_PANEL="#f5f6f8",
    BG_RAISED="#ffffff",      # raised is lighter here too: inputs, tiles, popups are white
    BG_HOVER="#cfd3da",
    ROW="#ffffff",
    ROW_ALT="#f4f5f7",
    ROW_HOVER="#dde0e6",
    GRID="#ced2d9",
    BORDER="#cbcfd6",
    BORDER_STRONG="#b2b7c0",
    TABLE_HEAD="#eceef2",     # gray, so the header reads above white rows
    INPUT_EDGE="#a0a5af",     # white fields need an edge on white dialogs
    BUTTON_EDGE="#a0a5af",
    BORDER_HOVER="#767b85",
    CONTROL_EDGE="#80858e",   # 3.4:1 on the panels
    CONTROL_EDGE_HOVER="#6b7079",
    SCROLL="#b4b8bf",
    SCROLL_HOVER="#9a9ea6",
    REST_FILL="#858a93",
    SHEEN="#18000000",
    TEXT="#1a1b1e",           # near black, 15.8:1 on the panels
    TEXT_DIM="#484c54",       # 8.0:1
    TEXT_FAINT="#565a62",     # 6.4:1 on the panels, 4.6:1 under the pointer (BG_HOVER)
    TEXT_OFF="#9a9ea6",
    HANDLE_HOVER="#000000",
    # ---- accent: the logo's gold. A fill tone (dark text on it, 9.5:1) and an ochre for thin marks (4.7:1),
    # since yellow lines and text on light gray can't be read (1.7:1).
    ACCENT="#f2b705",
    ACCENT_HOVER="#ffc523",
    ACCENT_PRESSED="#d9a404",
    ACCENT_OFF="#f1e6c2",
    ACCENT_OFF_TEXT="rgba(0, 0, 0, 90)",
    ACCENT_BRIGHT="#765a00",
    ACCENT_SOFT="#f9e4a0",
    ACCENT_TINT="rgba(138, 106, 0, 36)",
    SELECTED="#f3cd55",
    SELECTED_TEXT="#1a1b1e",
    TAB_FILL="#f9e29a",
    TAB_LINE="#9a7508",
    DOC_TAB="#ffffff",
    DOC_TAB_HOVER="#dcdfe5",
    ACCENT_TEXT="#1a1b1e",
    HUD_BG="#ffffff",
    HUD_LINE="#b2b7c0",
    HUD_SEP="rgba(0, 0, 0, 30)",
    TOOL_ON="#5f4800",
    TOOL_ON_BG="#f6d364",
    TOGGLE_ON="#b4bac4",
    OVER_ROW="rgba(0, 0, 0, 34)",
    ICC_ON="#16893c",
    ICC_ON_BG="rgba(22, 137, 60, 62)",
    LEVELS_ON_BG="rgba(154, 95, 0, 70)",
    OK="#2c7a4b",
    OK_SOFT="#dff0e5",
    WARN="#915900",
    WARN_SOFT="#f8ebd3",
    WARN_TINT="rgba(145, 89, 0, 26)",
    ERROR="#b8352a",
    ERROR_SOFT="#f6dcd9",
)
assert DARK.keys() == LIGHT.keys()
DARK.update(GLASS="#e40c0d0f", GLASS_EDGE="#14ffffff")    # the viewer's floating panels (scale bar, chips, overview)
LIGHT.update(GLASS="#f2ffffff", GLASS_EDGE="#30000000")

# Marks drawn on the slide itself keep one look in both themes (a light line or label on a dark edge or pill),
# since they must read on any stain, not on the interface.
SLIDE_TEXT = "#eef0f3"
SLIDE_SELECT = "#b79be0"

MODES = {"dark": DARK, "light": LIGHT}
MODE = "dark"
globals().update(DARK)

CLASS_COLORS = {
    "Glass": "#8d99a6",
    "Tissue": "#b48ad8",
    "Tumor": "#e05a55",
    "Stroma": "#5fae63",
    "Necrosis": "#e39a3b",
    "Artifact": "#4b97d9",
}
POSITIVE = "#f2c94c"
NEGATIVE = "#4cc3d9"

FONT_FAMILY = "Segoe UI"   # replaced by Inter once loaded
FONT_DIR = Path(__file__).parent / "assets" / "fonts"

QSS = """
* { outline: none; }
QWidget { color: @TEXT; font-family: "@FONT"; font-size: 12px; }
QMainWindow, #root { background: @BG; }

/* ---------- top bar ---------- */
#topBar { background: @BG; border-bottom: 1px solid @BORDER; }
#vsep { background: @BORDER_STRONG; }
#topBar QToolButton {
    background: transparent; border: none; border-radius: 6px; padding: 5px; color: @TEXT_DIM;
    min-width: 20px; min-height: 20px;
}
#topBar QToolButton:hover { background: @BG_HOVER; color: @TEXT; }
#topBar QToolButton:checked { background: @SELECTED; color: @TEXT; }
#topBar QToolButton#magButton { font-size: 11px; font-weight: 500; padding: 5px 7px; }
#ruoTag {
    color: @TEXT_FAINT; border: 1px solid @BORDER_STRONG; border-radius: 4px;
    padding: 0 7px; font-size: 10px; font-weight: 600; letter-spacing: 1px;
}

/* ---------- panels ---------- */
#sidePanel, #sidePanel QScrollArea, #sidePanel QScrollArea > QWidget > QWidget { background: @BG_PANEL; border: none; }
#panelTitle { font-size: 11px; font-weight: 600; letter-spacing: 1px; color: @TEXT_DIM; }
#sectionTitle { font-size: 11px; font-weight: 600; letter-spacing: 0.8px; color: @TEXT_DIM; }
QPushButton#foldHead {
    background: transparent; border: none; border-radius: 6px; text-align: left; padding: 6px 8px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.8px; color: @TEXT_DIM;
}
QPushButton#foldHead:hover { color: @TEXT; background: @BG_HOVER; }
#divider { background: @BORDER; min-height: 1px; max-height: 1px; border: none; }
QSplitter::handle { background: @BORDER; }

/* ---------- text roles ---------- */
#title { font-size: 14px; font-weight: 600; }
#h3 { font-size: 13px; font-weight: 600; }
#body { color: @TEXT; }
#dim { color: @TEXT_DIM; }
#faint { color: @TEXT_FAINT; font-size: 11px; }
#kvKey { color: @TEXT_DIM; }
#kvValue { color: @TEXT; }
#metricValue { font-size: 22px; font-weight: 600; color: @TEXT; }
#metricLabel { font-size: 11px; color: @TEXT_DIM; }
#metricTile { background: @BG_RAISED; border-radius: 8px; border: 1px solid @BORDER; }
#badge { background: @BG_RAISED; color: @TEXT_DIM; border-radius: 4px; padding: 1px 6px; font-size: 10.5px; font-weight: 500; }
#badgeOk { background: @OK_SOFT; color: @OK; border-radius: 4px; padding: 1px 6px; font-size: 10.5px; font-weight: 500; }
#badgeWarn { background: @WARN_SOFT; color: @WARN; border-radius: 4px; padding: 1px 6px; font-size: 10.5px; font-weight: 500; }
#badgeAccent { background: @ACCENT_SOFT; color: @ACCENT_BRIGHT; border-radius: 4px; padding: 1px 6px; font-size: 10.5px; font-weight: 500; }
#row { background: transparent; border-radius: 6px; }
#row:hover { background: @BG_HOVER; }
#rowSelected { background: @SELECTED; border-radius: 6px; }
#rowSelected:hover { background: @SELECTED; }
#docTabs { background: @BG; border-bottom: 1px solid @BORDER; }
#panelHeader { background: transparent; border-bottom: 1px solid @BORDER; }
#docTab { background: transparent; border: none;
          border-top-left-radius: 6px; border-top-right-radius: 6px; }
#docTabText { color: @TEXT; font-weight: 500; }
#docTabInactive { background: transparent; border: none;
                  border-top-left-radius: 6px; border-top-right-radius: 6px; }
#docTabTextDim:hover { color: @TEXT; }
#docTabTextDim { color: @TEXT_DIM; font-weight: 500; }
QToolButton#tabClose { background: transparent; border: none; border-radius: 4px; color: @TEXT_FAINT;
                       font-size: 14px; padding: 0 4px; min-width: 16px; min-height: 16px; }
QToolButton#tabClose:hover { background: @OVER_ROW; color: @TEXT; }
#hud { background: transparent; border: none; }   /* the bar paints its own rounded panel */
#hud QToolButton { background: transparent; border: none; border-radius: 6px; padding: 5px; color: @TEXT_DIM; }
#hud QToolButton:hover { background: transparent; color: @TEXT; }
#hud QToolButton:checked { background: @TOOL_ON_BG; }
#hud QToolButton#tool:checked { background: @TOOL_ON_BG; border: none; }
#hud QToolButton#toggle:checked { background: @TOGGLE_ON; color: @TEXT; }
#hud QToolButton#iccToggle:checked { background: @ICC_ON_BG; }
#hud QToolButton#iccToggle[noProfile="true"] { background: transparent; }
#hud QToolButton#levelsToggle:checked { background: @TOGGLE_ON; color: @TEXT; }
#hud QToolButton#levelsToggle[inUse="true"] { background: @LEVELS_ON_BG; }
#hud QToolButton#toggle[unavailable="true"] { background: transparent; }
#hud QToolButton#magButton { font-size: 11px; font-weight: 600; padding: 5px 6px; min-width: 22px; }
#hudSep { background: @HUD_SEP; }
QLineEdit#zoomInput { background: transparent; border: 1px solid transparent; border-radius: 6px;
                      min-height: 26px; padding: 0 2px; font-weight: 600; color: @TEXT; }
QLineEdit#zoomInput:hover { border-color: @BORDER_HOVER; }
QLineEdit#zoomInput:focus { border-color: @ACCENT_BRIGHT; background: @BG_RAISED; }
QRubberBand { border: 1px solid @ACCENT_BRIGHT; background: @ACCENT_TINT; }
#placeholder { border: 1px dashed @BORDER_STRONG; border-radius: 8px; background: transparent; }
#placeholderText { color: @TEXT_FAINT; }

/* ---------- right panel tabs ---------- */
QTabWidget#rightTabs::pane { border: none; border-top: 1px solid @BORDER; top: -1px; }
QTabWidget#rightTabs::tab-bar { left: 0; }
QTabWidget#rightTabs > QTabBar::tab {
    background: transparent; color: @TEXT_DIM; border: none; border-bottom: 2px solid transparent;
    height: 42px; padding: 0 8px; margin: 0; font-weight: 500;
}
QTabWidget#rightTabs > QTabBar::tab:hover { color: @TEXT; }
QTabWidget#rightTabs > QTabBar::tab:selected { color: @TEXT; border-bottom: 2px solid transparent; }

/* ---------- buttons ---------- */
QPushButton {
    background: @BG_RAISED; border: 1px solid @BUTTON_EDGE; border-radius: 6px;
    padding: 0 12px; min-height: 28px; color: @TEXT; font-weight: 500;
}
QPushButton:hover { background: @BG_HOVER; border-color: @BORDER_HOVER; }
QPushButton:pressed { background: @BG_PANEL; }
QPushButton:checked { background: @ACCENT_SOFT; border-color: @ACCENT_BRIGHT; color: @TEXT; }
QPushButton#primary { background: @ACCENT; border: 1px solid @ACCENT; color: @ACCENT_TEXT; }
QPushButton#primary:hover { background: @ACCENT_HOVER; border-color: @ACCENT_HOVER; }
QPushButton#primary:checked { background: @ACCENT_PRESSED; }
QPushButton:disabled { background: @BG_PANEL; border-color: @BORDER_STRONG; color: @TEXT_OFF; }
QPushButton#primary:disabled { background: @ACCENT_OFF; border-color: @ACCENT_OFF; color: @ACCENT_OFF_TEXT; }
QPushButton#ghost { background: transparent; border: none; color: @TEXT_DIM; padding: 0 6px; }
QPushButton#ghost:hover { color: @TEXT; background: @BG_HOVER; }
QToolButton#iconButton { background: transparent; border: none; border-radius: 6px; padding: 4px; }
QToolButton#iconButton:hover { background: @BG_HOVER; }
QToolButton#iconButton:pressed, QToolButton#themeButton:pressed { background: @SELECTED; }
QToolButton#rowButton { background: transparent; border: none; border-radius: 4px; padding: 0; }
QToolButton#rowButton:hover { background: @OVER_ROW; }
QToolButton#foldButton { background: transparent; border: none; color: @TEXT_DIM; padding: 2px 0; font-size: 12px; min-height: 24px; }
QToolButton#foldButton:hover { color: @TEXT; }
/* choices side by side (widgets.Choice), the Train tab's model types, setup box and model name */
QFrame#choiceBox { background: @BG_RAISED; border: 1px solid @BUTTON_EDGE; border-radius: 7px; }
QPushButton#choice { background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 0 3px; min-height: 22px; color: @TEXT_DIM; }
QPushButton#choice:hover { background: @BG_HOVER; color: @TEXT; }
QPushButton#choice:checked { background: @SELECTED; color: @SELECTED_TEXT; }
QPushButton#choice:disabled { background: transparent; border-color: transparent; color: @TEXT_OFF; }
QPushButton#choice:checked:disabled { background: @ACCENT_OFF; color: @TEXT_DIM; }
QPushButton#typeCard { border-radius: 8px; padding: 0; min-height: 0; }
#cardName { color: @TEXT; font-size: 13px; font-weight: 500; }
#cardName:disabled { color: @TEXT_OFF; }
#noteWarn { color: @WARN; }
#pageTitle { color: @TEXT; font-size: 16px; font-weight: 600; }
QPushButton#back { background: transparent; border: 1px solid transparent; color: @TEXT_DIM; padding: 0 8px 0 0; }
QPushButton#back:hover { color: @TEXT; background: @BG_HOVER; }
QPushButton#back:disabled { background: transparent; border-color: transparent; color: @TEXT_OFF; }
QFrame#setupBox { background: @BG_RAISED; border: 1px solid @ACCENT_BRIGHT; border-radius: 8px; }
QLineEdit#modelName { background: transparent; border: 1px solid transparent; padding: 0; color: @TEXT; font-size: 16px; font-weight: 600; }
QLineEdit#modelName[editing="true"] { background: @BG_RAISED; border-color: @ACCENT_BRIGHT; padding: 0 6px; }
/* keyboard focus (Tab), never after a click: theme.FocusRing sets kbFocus on the button reached by the keyboard */
QPushButton#choice[kbFocus="true"], QPushButton#typeCard[kbFocus="true"], QPushButton#back[kbFocus="true"] { border: 1px solid @ACCENT_BRIGHT; }
QPushButton[kbFocus="true"], QPushButton#primary[kbFocus="true"], QPushButton#ghost[kbFocus="true"] { border: 1px solid @ACCENT_BRIGHT; }
QToolButton[kbFocus="true"], QToolButton#iconButton[kbFocus="true"], QToolButton#rowButton[kbFocus="true"],
QToolButton#foldButton[kbFocus="true"], QToolButton#themeButton[kbFocus="true"], QToolButton#tabClose[kbFocus="true"],
#hud QToolButton[kbFocus="true"] { border: 1px solid @ACCENT_BRIGHT; }
QCheckBox[kbFocus="true"]::indicator, QRadioButton[kbFocus="true"]::indicator { border: 1px solid @ACCENT_BRIGHT; background: @ACCENT_TINT; }
QCheckBox[kbFocus="true"]::indicator:checked { background: @ACCENT; }
/* the saved-models list (pickers.ModelList) */
QFrame#modelPopup { background: @BG_RAISED; border: 1px solid @BORDER_STRONG; border-radius: 8px; }
QFrame#modelPopup QListWidget { background: transparent; outline: none; }

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: @BG_RAISED; border: 1px solid @INPUT_EDGE; border-radius: 6px;
    padding: 0 8px; min-height: 28px; selection-background-color: @ACCENT; selection-color: @ACCENT_TEXT; color: @TEXT;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: @BORDER_HOVER; }
QTextEdit, QPlainTextEdit {
    background: @BG_RAISED; border: 1px solid @INPUT_EDGE; border-radius: 6px; padding: 2px;
    selection-background-color: @ACCENT; selection-color: @ACCENT_TEXT; color: @TEXT;
}
QTextEdit:focus, QPlainTextEdit:focus { border-color: @ACCENT_BRIGHT; }
QLineEdit, QTextEdit, QPlainTextEdit { placeholder-text-color: @TEXT_FAINT; }
QLineEdit:focus, QComboBox:focus, QComboBox:on, QSpinBox:focus, QDoubleSpinBox:focus { border-color: @ACCENT_BRIGHT; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { border: none; width: 18px; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(@CHEVRON_UP); width: 9px; height: 9px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(@CHEVRON); width: 9px; height: 9px; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: url(@CHEVRON); width: 10px; height: 10px; }
QComboBox QAbstractItemView {
    background: @BG_RAISED; border: 1px solid @BORDER_STRONG; padding: 4px; outline: none;
    selection-background-color: @SELECTED; selection-color: @SELECTED_TEXT;
}
QComboBox QAbstractItemView::item:selected, QComboBox QAbstractItemView::item:hover {   /* else Windows draws its own blue */
    background: @SELECTED; color: @SELECTED_TEXT; border-radius: 4px;
}

/* ---------- lists, trees, tables ---------- */
QListWidget, QTreeWidget, QTableWidget, QListView { background: transparent; border: none; }
QListWidget::item { padding: 5px 6px; border-radius: 6px; }
QListWidget::item:hover { background: @BG_HOVER; }
QListWidget::item:selected { background: @SELECTED; color: @SELECTED_TEXT; }
QTableWidget { gridline-color: transparent; selection-background-color: @SELECTED; }
QTableWidget::item { padding: 0 8px; border-bottom: 1px solid @BORDER; }
QTableWidget::item:selected { background: @SELECTED; color: @SELECTED_TEXT; }
QHeaderView { background: transparent; border: none; }
/* every table of data (widgets.data_table): one look: rows in two grays, hairlines between rows and columns,
   a header band; also drawn by hand in the Review tab's summary (review_tab.SummaryGrid) */
QTreeView#dataTable, QTableView#dataTable {
    font-size: 11px; background: @ROW; alternate-background-color: @ROW_ALT; border: 1px solid @GRID;
    show-decoration-selected: 1;
}
QTreeView#dataTable::item, QTableView#dataTable::item {
    padding: 1px 6px; border: none; border-right: 1px solid @GRID; border-bottom: 1px solid @GRID;
}
QTreeView#dataTable::item:hover, QTableView#dataTable::item:hover { background: @ROW_HOVER; }
QTreeView#dataTable::item:selected, QTableView#dataTable::item:selected {
    background: @SELECTED; color: @SELECTED_TEXT; border-right: 1px solid @SELECTED; border-bottom: 1px solid @SELECTED;   /* one bar, no cell lines */
}
QTreeView#dataTable::branch { border-bottom: 1px solid @GRID; }
QTreeView#dataTable::branch:selected { background: @SELECTED; }
QTreeView#dataTable::branch:has-children:closed { image: url(@CHEVRON_RIGHT); }
QTreeView#dataTable::branch:has-children:open { image: url(@CHEVRON); }
QTreeView#dataTable QHeaderView::section, QTableView#dataTable QHeaderView::section {
    background: @TABLE_HEAD; font-size: 10px; padding: 4px 6px;
    border: none; border-right: 1px solid @GRID; border-bottom: 1px solid @BORDER_STRONG;
}
#tableHead { color: @TEXT_FAINT; font-size: 10px; font-weight: 600; }
QHeaderView::section:hover { color: @TEXT; }
QHeaderView::up-arrow { image: url(@CHEVRON_UP); width: 9px; height: 9px; subcontrol-position: center right; right: 4px; }
QHeaderView::down-arrow { image: url(@CHEVRON); width: 9px; height: 9px; subcontrol-position: center right; right: 4px; }
QHeaderView::section {
    background: transparent; border: none; border-bottom: 1px solid @BORDER_STRONG;
    padding: 6px 8px; color: @TEXT_FAINT; font-size: 10.5px; font-weight: 600;
}

QTreeWidget#folders { show-decoration-selected: 1; }
QTreeWidget#folders::item { padding: 5px 2px; border: none; }
QTreeWidget#folders::item:hover, QTreeWidget#folders::branch:hover { background: @BG_HOVER; }
QTreeWidget#folders::item:selected, QTreeWidget#folders::branch:selected { background: @SELECTED; color: @SELECTED_TEXT; }
QTreeWidget#folders::branch { background: transparent; }
QTreeWidget#folders::branch:has-children:closed { image: url(@CHEVRON_RIGHT); }
QTreeWidget#folders::branch:has-children:open { image: url(@CHEVRON); }
QSplitter#dbSplit::handle { background: @BORDER; height: 1px; }

/* ---------- sliders, progress ---------- */
QSlider { min-height: 18px; }
QSlider::groove:horizontal { height: 3px; background: @BORDER_STRONG; border-radius: 1px; }
QSlider::sub-page:horizontal { background: @ACCENT_BRIGHT; border-radius: 1px; }
QSlider::handle:horizontal { background: @TEXT; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; }
QSlider::handle:horizontal:hover { background: @HANDLE_HOVER; }
QProgressBar { background: @BG_HOVER; border: none; border-radius: 2px; max-height: 4px; min-height: 4px; color: transparent; }
QProgressBar::chunk { background: @ACCENT_BRIGHT; border-radius: 2px; }
QProgressBar[stage="training"]::chunk { background: @TEXT_DIM; }

/* ---------- check boxes, radios ---------- */
QCheckBox, QRadioButton { spacing: 8px; color: @TEXT; }
QCheckBox::indicator, QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid @CONTROL_EDGE; background: transparent; }
QCheckBox::indicator { border-radius: 4px; }
QCheckBox::indicator:hover, QRadioButton::indicator:hover { border-color: @CONTROL_EDGE_HOVER; }
QCheckBox::indicator:checked { background: @ACCENT; border-color: @ACCENT; image: url(@CHECK); }
QRadioButton::indicator { border-radius: 8px; }
QRadioButton::indicator:checked { border: 4px solid @ACCENT_BRIGHT; width: 8px; height: 8px; }
QCheckBox:disabled { color: @TEXT_OFF; }
QCheckBox::indicator:disabled { border-color: @BORDER_STRONG; }
QTreeView::indicator { width: 14px; height: 14px; border: 1px solid @CONTROL_EDGE; border-radius: 4px; background: transparent; }
QTreeView::indicator:hover { border-color: @CONTROL_EDGE_HOVER; }
QTreeView::indicator:checked { background: @ACCENT; border-color: @ACCENT; image: url(@CHECK); }
QTreeView::indicator:indeterminate { background: @ACCENT_SOFT; border-color: @ACCENT; }

/* ---------- scroll bars ---------- */
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: @SCROLL; border-radius: 2px; min-height: 32px; }
QScrollBar::handle:horizontal { background: @SCROLL; border-radius: 2px; min-width: 32px; }
QScrollBar::handle:hover { background: @SCROLL_HOVER; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QScrollBar[active="false"]::handle:vertical, QScrollBar[active="false"]::handle:horizontal { background: transparent; }

/* ---------- window chrome ---------- */
QMenuBar { background: @BG_DEEP; color: @TEXT_DIM; padding: 6px 6px; font-size: 12px; border-bottom: 1px solid @BORDER; }
QMenuBar::item { padding: 5px 10px; border-radius: 6px; background: transparent; }
#topRow { background: @BG_DEEP; border-bottom: 1px solid @BORDER; }
#topRow QMenuBar { border: none; background: transparent; }
QToolButton#themeButton { background: transparent; border: none; border-radius: 6px; padding: 4px; }
QToolButton#themeButton:hover { background: @BG_HOVER; }
QMenuBar::item:selected { background: @BG_HOVER; color: @TEXT; }
QMenu { background: @BG_RAISED; border: 1px solid @BORDER_STRONG; border-radius: 8px; padding: 4px; }
QMenu::item { padding: 6px 28px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background: @SELECTED; color: @SELECTED_TEXT; }
QMenu::separator { height: 1px; background: @BORDER_STRONG; margin: 4px 8px; }
QMenu::item:disabled { color: @TEXT_OFF; }
QMenu::item:disabled:selected { background: transparent; }   /* it can't be picked: nothing lights up */
#statusRow { background: @BG_DEEP; border-top: 1px solid @BORDER; min-height: 24px; max-height: 24px; }
#statusRow QLabel { color: @TEXT_FAINT; padding: 0 20px 0 0; font-size: 11px; }
QToolTip { background: @BG_RAISED; color: @TEXT; border: 1px solid @BORDER_STRONG; padding: 4px 8px; border-radius: 4px; }
QMessageBox, QDialog { background: @BG_PANEL; }
#dialogTitle { font-size: 20px; font-weight: 700; letter-spacing: 3px; color: @TEXT; }
"""


def load_fonts():
    """Register the bundled Inter font. Returns the family name to use."""
    global FONT_FAMILY
    families = set()
    for f in sorted(FONT_DIR.glob("Inter-*.ttf")):
        fid = QFontDatabase.addApplicationFont(str(f))
        families.update(QFontDatabase.applicationFontFamilies(fid))
    if "Inter" in families:
        FONT_FAMILY = "Inter"
    return FONT_FAMILY


def font(px, weight=QFont.Normal):
    f = QFont(FONT_FAMILY)
    f.setPixelSize(int(px))
    f.setWeight(weight)
    return f


def fill(template):
    """`template` with every @TOKEN replaced by the current theme's value."""
    tokens = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, str)}
    s = template
    for k in sorted(tokens, key=len, reverse=True):   # longest first: BG_HOVER before BG
        s = s.replace("@" + k, tokens[k])
    return s


def stylesheet(check_png, chevron_png, chevron_right_png, chevron_up_png=""):
    s = QSS.replace("@FONT", FONT_FAMILY).replace("@CHECK", check_png).replace("@CHEVRON_RIGHT", chevron_right_png).replace("@CHEVRON_UP", chevron_up_png).replace("@CHEVRON", chevron_png)
    return fill(s)


def styled(widget, template):
    """Give `widget` its own stylesheet written with @TOKENS; it is filled in again when the theme changes.
    Use this, not setStyleSheet with theme colors, for any per-widget style that names a color."""
    widget.setProperty("themeQss", template)
    widget.setStyleSheet(fill(template))


# Called after every theme switch (no arguments), for things that keep colors themselves: text built as HTML,
# icons kept aside to be swapped in later. Most things need nothing: see switch().
LISTENERS = []


def on_change(callback):
    LISTENERS.append(callback)
    return callback


def set_mode(mode):
    global MODE
    MODE = mode if mode in MODES else "dark"
    globals().update(MODES[MODE])


PREFS = ("system", "light", "dark")        # the choices; "system" follows Windows


def system_mode():
    """Windows' own light or dark choice for apps; dark when Qt can't tell (or before the app exists)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        return "dark"
    return "light" if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Light else "dark"


def saved_pref():
    """System, light or dark, as last chosen. A new user (nothing saved) follows Windows."""
    from . import dialogs
    v = str(dialogs.settings().value("view/theme", "system"))
    return v if v in PREFS else "system"


def resolve(pref):
    return system_mode() if pref == "system" else pref


def saved_mode():
    """The theme to show now: "dark" or "light"."""
    return resolve(saved_pref())


def choose(app, pref):
    """Make `pref` (system, light or dark) the saved choice and show its theme at once."""
    from . import dialogs
    pref = pref if pref in PREFS else "system"
    dialogs.settings().setValue("view/theme", pref)
    switch(app, resolve(pref))


def switch(app, mode):
    """Change the theme while the app runs. The stylesheet and palette are set again, every icon made by
    icons.icon() is redrawn in its new colors, per-widget styles from styled() are filled in again, list and
    tree items keep their meaning (an item drawn in TEXT_FAINT stays faint), and everything repaints, so
    painted widgets that read theme.NAME as they paint need nothing. (choose() saves the choice.)"""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItemIterator, QListWidget, QTableWidget
    from . import icons

    old = MODES[MODE]
    set_mode(mode)
    if MODES[MODE] is old:
        return
    new = MODES[MODE]
    remap = {}                       # old color -> new color, the commonest roles winning a shared value
    for k in sorted(old, key=lambda k: k in icons.PREFERRED_ROLES):
        if old[k].startswith("#"):
            remap[QColor(old[k]).name(QColor.HexArgb)] = QColor(new[k])
    _apply_colors(app)

    def recolor_items(items):
        """`items`: (item, number of columns), or (item, None) for list and table items (one color each)."""
        for it, n in items:
            for c in (range(n) if n is not None else (None,)):
                br = it.foreground(c) if c is not None else it.foreground()
                if br.style() != Qt.NoBrush:
                    c2 = remap.get(br.color().name(QColor.HexArgb))
                    if c2 is not None:
                        it.setForeground(c, c2) if c is not None else it.setForeground(c2)
                ic = it.icon(c) if c is not None else it.icon()
                if not ic.isNull():
                    ic2 = icons.recolored(ic)
                    if ic2.cacheKey() != ic.cacheKey():
                        it.setIcon(c, ic2) if c is not None else it.setIcon(ic2)

    for w in app.allWidgets():
        qss = w.property("themeQss")
        if qss:
            w.setStyleSheet(fill(qss))
        icons.refresh(w)
        cache = getattr(w, "_overlay_cache", None)    # the viewer's floating panels, drawn once and kept
        if isinstance(cache, dict):
            cache.clear()
        if isinstance(w, (QTreeWidget, QListWidget, QTableWidget)):
            blocked = w.blockSignals(True)   # recoloring is no edit: no itemChanged (e.g. "folder renamed")
            if isinstance(w, QTreeWidget):
                itr = QTreeWidgetItemIterator(w)
                items = []
                while itr.value():
                    items.append((itr.value(), w.columnCount()))
                    itr += 1
                recolor_items(items)
            elif isinstance(w, QListWidget):
                recolor_items((w.item(i), None) for i in range(w.count()))
            else:
                recolor_items((w.item(r, c), None) for r in range(w.rowCount()) for c in range(w.columnCount())
                              if w.item(r, c) is not None)
            w.blockSignals(blocked)
        w.update()
    for cb in list(LISTENERS):
        try:
            cb()
        except RuntimeError:                 # its window was closed and deleted: forget it
            LISTENERS.remove(cb)


def apply(app):
    load_fonts()
    base = font(12)
    base.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(base)
    # Windows slides dropdown lists open from a snapshot; with this stylesheet the snapshot and the real
    # list differ, so the list blinks as it opens. Open them at once instead.
    from PySide6.QtCore import Qt
    app.setEffectEnabled(Qt.UI_AnimateCombo, False)
    _apply_colors(app)
    global _FOCUS_RING
    if _FOCUS_RING is None:
        _FOCUS_RING = _make_focus_ring()
        app.installEventFilter(_FOCUS_RING)


_FOCUS_RING = None


def _make_focus_ring():
    """A button reached with the keyboard (Tab, Shift+Tab, a shortcut) shows a ring; one clicked does not
    (like the web's :focus-visible). Sets the kbFocus property the stylesheet draws."""
    from PySide6.QtCore import QEvent, QObject, Qt
    from PySide6.QtWidgets import QAbstractButton

    keys = (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)

    class FocusRing(QObject):
        def eventFilter(self, obj, e):
            t = e.type()
            if t in (QEvent.FocusIn, QEvent.FocusOut) and isinstance(obj, QAbstractButton):
                on = t == QEvent.FocusIn and e.reason() in keys
                if bool(obj.property("kbFocus")) != on:
                    obj.setProperty("kbFocus", on)
                    obj.style().unpolish(obj)
                    obj.style().polish(obj)
                    obj.update()
            return False
    return FocusRing()


def _apply_colors(app):
    from . import icons   # needs a QApplication to exist

    p = QPalette()
    for role, c in ((QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, BG_RAISED),
                    (QPalette.AlternateBase, BG_PANEL), (QPalette.Text, TEXT), (QPalette.Button, BG_RAISED),
                    (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, ACCENT_TEXT),
                    (QPalette.PlaceholderText, TEXT_FAINT), (QPalette.ToolTipBase, BG_RAISED), (QPalette.ToolTipText, TEXT)):
        p.setColor(role, QColor(c))
    # Cleared first: going from one full stylesheet straight to another makes Qt patch every live widget (2.2 s
    # in the running app); from none it is 0.4 s, with the same result. Nothing paints in between.
    if app.styleSheet():
        app.setStyleSheet("")
    app.setPalette(p)
    app.setStyleSheet(stylesheet(icons.checkmark_file(), icons.chevron_file(), icons.chevron_file("right"),
                                 icons.chevron_file("up")))
