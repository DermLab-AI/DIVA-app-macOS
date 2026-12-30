"""DIVA's documents (Help > User guide, How DIVA works, Third-party notices) in windows of DIVA's own, formatted, with
their sections listed on the left.

They are turned into HTML here (only the Markdown they use: headings, paragraphs, lists, tables, code, links, bold,
italic, quotes), so headings get anchors for the links inside them and nothing depends on what opens .md files."""
import html
import sys
import re
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QTextBrowser

from . import theme
from .chrome import PanelDialog

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "docs" / "user-guide.md"
METHODS = ROOT / "docs" / "how-it-works.md"
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"


def slug(heading):
    """A heading's anchor, as the guide's own links write it (GitHub's rule)."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def _inline(text):
    codes = []

    def keep(m):
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]+)`", keep, text)
    s = html.escape(s.replace("\\\\", "\\"), quote=False)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)


_ITEM = re.compile(r"^( *)([-*]|\d+\.) +(.*)$")


def _list_html(lines):
    """A run of list lines (items, their wrapped lines, nested items) as nested <ol> / <ul>."""
    items = []                                   # [indent, ordered, text]
    for line in lines:
        m = _ITEM.match(line)
        if m:
            items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3)])
        elif line.strip() and items:
            items[-1][2] += " " + line.strip()
    out, open_ = [], []                          # open_: (indent, tag)
    for indent, ordered, text in items:
        tag = "ol" if ordered else "ul"
        while open_ and indent < open_[-1][0]:
            out.append(f"</li></{open_.pop()[1]}>")
        if open_ and indent == open_[-1][0]:
            out.append("</li>")
        else:
            out.append(f"<{tag}>")
            open_.append((indent, tag))
        out.append(f"<li>{_inline(text)}")
    while open_:
        out.append(f"</li></{open_.pop()[1]}>")
    return "".join(out)


def _table_html(lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    head, body = rows[0], rows[2:]
    out = [f'<table border="1" cellspacing="0" cellpadding="6" width="100%" '
           f'style="border-color:{theme.GRID}; border-style:solid; margin-bottom:10px">']
    out.append("<tr>" + "".join(f'<th align="left" bgcolor="{theme.BG_RAISED}">{_inline(c)}</th>' for c in head) + "</tr>")
    for row in body:
        out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>")
    return "".join(out) + "</table>"


def to_html(markdown):
    """(HTML, [(level, heading)]) for a document. Its own Contents section is left out: the window has the list."""
    markdown = re.sub(r"## Contents\n.*?\n---\n", "", markdown.replace("\r\n", "\n"), flags=re.S)
    lines = markdown.split("\n")
    out, headings, i = [], [], 0
    while i < len(lines):
        line = lines[i]
        h = re.match(r"^(#{1,3}) +(.*)$", line)
        if h:
            level, text = len(h.group(1)), h.group(2)
            headings.append((level, text))
            out.append(f'<a name="{slug(text)}"></a><h{level}>{_inline(text)}</h{level}>')
            i += 1
        elif line.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            code = html.escape("\n".join(lines[i + 1:j]))
            out.append(f'<table width="100%" cellpadding="9" style="margin-bottom:10px"><tr><td bgcolor="{theme.BG_RAISED}">'
                       f'<pre style="white-space:pre-wrap; margin:0">{code}</pre></td></tr></table>')
            i = j + 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(_table_html(lines[i:j]))
            i = j
        elif line.startswith(">"):
            j = i
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            text = " ".join(x.lstrip("> ") for x in lines[i:j])
            out.append(f'<table width="100%" cellpadding="10" style="margin-bottom:10px"><tr><td bgcolor="{theme.TAB_FILL}">'
                       f"{_inline(text)}</td></tr></table>")
            i = j
        elif _ITEM.match(line):
            j = i
            while j < len(lines) and lines[j].strip() and (_ITEM.match(lines[j]) or lines[j].startswith(" ")):
                j += 1
            out.append(_list_html(lines[i:j]))
            i = j
        elif not line.strip() or line.strip() == "---":
            i += 1
        else:
            j = i
            while j < len(lines) and lines[j].strip() and not re.match(r"^(#|```|\||>|---)", lines[j]) \
                    and not _ITEM.match(lines[j]):
                j += 1
            out.append(f"<p>{_inline(' '.join(x.strip() for x in lines[i:j]))}</p>")
            i = j
    return "".join(out), headings


class GuideWindow(PanelDialog):
    def __init__(self, parent=None, path=PATH):
        super().__init__(parent, resizable=True)
        self.setModal(False)
        body, headings = to_html(Path(path).read_text(encoding="utf-8"))
        self.setWindowTitle("User guide" if path == PATH else headings[0][1])
        h = QHBoxLayout(self.body)
        h.setContentsMargins(10, 0, 10, 12)
        h.setSpacing(10)
        self.sections = QListWidget()
        self.sections.setFixedWidth(230)
        self.sections.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for level, text in headings[1:]:                        # (the first is the document's own title)
            if level == 3:
                continue
            it = QListWidgetItem(text.upper() if level == 1 else text)
            it.setData(Qt.UserRole, slug(text))
            if level == 1:                                  # a part of the guide: a heading in the list too
                f = QFont(self.font())
                f.setPixelSize(10)
                f.setWeight(QFont.DemiBold)
                it.setFont(f)
                it.setFlags(Qt.ItemIsEnabled)
            self.sections.addItem(it)
        self.sections.itemClicked.connect(lambda it: self.go(it.data(Qt.UserRole)))
        h.addWidget(self.sections)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.text.anchorClicked.connect(self._link)
        theme.styled(self.text, "QTextBrowser { background: @BG_PANEL; border: 1px solid @BORDER_STRONG;"
                                " border-radius: 8px; padding: 6px 14px; font-size: 13px; }")
        self._path = path
        self._render()
        theme.on_change(self._render)          # the page's colors are written into it
        h.addWidget(self.text, 1)
        screen = (parent.screen() if parent is not None else self.screen()).availableGeometry()
        self.resize(min(1100, screen.width() - 80), min(820, screen.height() - 80))

    def _render(self):
        body, _ = to_html(Path(self._path).read_text(encoding="utf-8"))
        mono = "Menlo" if sys.platform == "darwin" else "Consolas"
        if sys.platform == "darwin" and self._path == PATH:
            body = body.replace("Ctrl+", "Cmd+").replace("Alt+", "Option+")
        bar = self.text.verticalScrollBar()
        at = bar.value()
        self.text.document().setDefaultStyleSheet(
            f"body {{ color: {theme.TEXT}; font-size: 13px; }} a {{ color: {theme.TOOL_ON}; }}"
            f"h1 {{ font-size: 21px; margin-top: 22px; }} h2 {{ font-size: 17px; margin-top: 18px; }}"
            f"h3 {{ font-size: 14px; margin-top: 12px; }} p, li {{ line-height: 135%; }}"
            f"code, pre {{ font-family: {mono}; }} th {{ font-weight: 600; }}")
        self.text.setHtml(f"<body>{body}</body>")
        bar.setValue(at)

    def go(self, anchor):
        if anchor:
            self.text.scrollToAnchor(anchor)

    def _link(self, url):
        s = url.toString()
        if s.startswith("#"):
            self.go(s[1:])
        elif url.scheme() in ("http", "https"):
            QDesktopServices.openUrl(QUrl(s))
        elif not url.scheme():                                  # another of DIVA's own files
            rel, _, anchor = s.partition("#")
            p = (Path(self._path).parent / rel).resolve()
            if not p.is_file() or not p.is_relative_to(ROOT):
                return
            if p.suffix == ".md":
                self.parent().open_doc(p, anchor)
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
