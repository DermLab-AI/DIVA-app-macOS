"""Starting DIVA: a loading screen with a progress bar, up before the heavy libraries load.

`python -m workbench` comes here first. Only Qt and DIVA's light modules (theme, icons, branding) are imported
before the loading screen shows; the rest then loads in stages on a worker thread, while this thread plays the intro
animation and moves the bar. How long each stage took is
remembered (QSettings "startup/seconds"), so next time the bar moves in step with the real wait.
Also here, because they must run before the QApplication is made: the taskbar identity and the GPU choice.
"""
# Modified for the macOS port to show the DermLab and Apple Silicon artwork.
import ctypes
import gc
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import (QByteArray, QEasingCurve, QEventLoop, QPropertyAnimation, QRect, QRectF, QSettings, Qt,
                            QTimer)
from PySide6.QtGui import QColor, QGuiApplication, QMovie, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

from . import icons, theme
from .branding import APP_FULL_NAME, APP_NAME, APP_VERSION, mac_launcher


APP_ID = "DIVA.PathologyWorkbench"         # (tools/installer/diva.iss has it too)


def set_app_id():
    """Give the process its own taskbar identity, so Windows shows the DIVA icon, not Python's, and a named mutex, so
    the installer knows DIVA is running (it asks to close it before replacing its files)."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
            ctypes.windll.kernel32.CreateMutexW(None, False, APP_ID)          # (open until the process ends)
        except Exception:
            pass


def shield_children():
    """The installed DIVA runs with -E -s, so the settings of another Python on this computer (PYTHONPATH, the
    person's own packages) don't reach it: nor should they reach the processes it starts."""
    if sys.flags.ignore_environment:
        for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONOPTIMIZE", "PYTHONINSPECT"):
            os.environ.pop(k, None)
        os.environ["PYTHONNOUSERSITE"] = "1"


def choose_adapter():
    """On a laptop with two GPUs, use the one the screen is connected to.

    Qt takes the first adapter Windows lists, which on hybrid laptops is often the discrete GPU even
    when the screen hangs off the integrated one; every frame would then be copied across. Drawing
    slide tiles is light work, so the display's own GPU is the better choice (and leaves the discrete
    one idle and cool for AI work). Call before the QApplication is created. Keeps an explicit
    QT_D3D_ADAPTER_INDEX; returns the chosen adapter's name, or None."""
    if sys.platform != "win32" or "QT_D3D_ADAPTER_INDEX" in os.environ:
        return None
    try:
        adapters = _dxgi_adapters()
    except Exception:
        return None
    for i, (name, flags, has_output, _mem) in enumerate(adapters):
        if has_output and not flags & 2:                       # 2: DXGI_ADAPTER_FLAG_SOFTWARE
            os.environ["QT_D3D_ADAPTER_INDEX"] = str(i)
            return name
    return None


def _dxgi_adapters():
    """[(name, flags, has a display output, dedicated memory bytes)] in DXGI's order (the order Qt uses), via plain COM calls."""
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                    ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("LuidLow", wintypes.DWORD), ("LuidHigh", wintypes.LONG), ("Flags", wintypes.UINT)]

    def method(obj, index, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

    def release(obj):
        method(obj, 2)(obj)

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    dxgi = ctypes.WinDLL("dxgi")
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) < 0:
        return []
    out = []
    try:
        i = 0
        while True:
            adapter = ctypes.c_void_p()                        # IDXGIFactory1::EnumAdapters1 (vtable 12)
            if method(factory, 12, wintypes.UINT, ctypes.c_void_p)(factory, i, ctypes.byref(adapter)) < 0:
                break
            try:
                desc = DESC1()                                 # IDXGIAdapter1::GetDesc1 (vtable 10)
                method(adapter, 10, ctypes.c_void_p)(adapter, ctypes.byref(desc))
                output = ctypes.c_void_p()                     # IDXGIAdapter::EnumOutputs (vtable 7)
                has_output = method(adapter, 7, wintypes.UINT, ctypes.c_void_p)(adapter, 0, ctypes.byref(output)) >= 0
                if has_output and output:
                    release(output)
                out.append((desc.Description, desc.Flags, has_output, int(desc.DedicatedVideoMemory)))
            finally:
                release(adapter)
            i += 1
    finally:
        release(factory)
    return out


def make_app(argv):
    """The QApplication, set up as DIVA needs it (taskbar identity and GPU chosen first)."""
    set_app_id()
    # Tile decoding runs on worker threads that share Python's GIL with the interface thread.
    # A shorter hand-over interval (default 5 ms) lets the interface get it back sooner, so
    # frames aren't held up while several tiles decode.
    sys.setswitchinterval(0.002)
    choose_adapter()                           # the GPU the screen is connected to (before Qt starts)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    if not os.environ.get("DIVA_DATA"):                    # (tests keep their own settings, never the real ones)
        from . import dialogs
        dialogs.carry_over_old_settings()
    app.setWindowIcon(icons.app_icon())
    theme.set_mode(theme.saved_mode())         # dark or light, as last chosen (the switch at the top right)
    theme.apply(app)
    return app


# ---------------------------------------------------------------- the loading screen
INTRO = Path(__file__).parent / "assets" / "brand" / "intro.webp"   # made from logo-source.png (tools/make_brand.py)


class Splash(QWidget):
    """The loading screen: the intro animation (played once, then held on the finished emblem), the full name,
    what is loading and a thin progress bar."""
    W, H = 420, 300
    MARGIN = 32
    MAC_CREDITS = ("DIVA Courtesy of Daniel Martin", "macOS port courtesy of DermLab")
    # Reserve the full two-line mark on Mac. The animated DIVA fills its upper left.
    LOGO, LOGO_H, LOGO_Y = (330, 97, 37) if sys.platform == "darwin" else (300, 84, 58)
    INTRO_WIDTH = round(LOGO * 1229 / 1748) if sys.platform == "darwin" else LOGO

    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(self.W, self.H)
        self.setWindowTitle(APP_NAME)
        if sys.platform == "darwin":
            self.setAccessibleDescription("\n".join(self.MAC_CREDITS))
        self.text, self.value = "Starting…", 0.0
        self.frame = None                       # the current animation frame, scaled for the screen
        self.done = False                       # the animation reached its last frame
        self.mac_logo = icons.wordmark(self.LOGO, self.devicePixelRatioF()) if sys.platform == "darwin" else None
        self.movie = QMovie(str(INTRO), QByteArray(), self)
        self.movie.setCacheMode(QMovie.CacheNone)
        self.movie.frameChanged.connect(self._frame)
        if not self.movie.isValid():            # no animation: the still wordmark
            self.done = True
            self.frame = self.mac_logo if self.mac_logo is not None else icons.wordmark(self.LOGO)
        scr = QGuiApplication.primaryScreen()
        if scr is not None:
            self.move(scr.availableGeometry().center() - self.rect().center())

    def start(self):
        if self.movie.isValid():
            self.movie.start()

    def _logo_rect(self):
        return QRect((self.W - self.LOGO) // 2, self.LOGO_Y, self.LOGO, self.LOGO_H)

    def _frame(self, n):
        """Each frame is scaled once, smoothly, to the screen's own pixels (drawing it then needs no scaling)."""
        dpr = self.devicePixelRatioF()
        pm = self.movie.currentPixmap().scaledToWidth(round(self.INTRO_WIDTH * dpr), Qt.SmoothTransformation)
        pm.setDevicePixelRatio(dpr)
        self.frame = pm
        if n >= self.movie.frameCount() - 1:    # play once, then hold the finished emblem
            self.movie.setPaused(True)
            if self.mac_logo is not None:
                self.frame = self.mac_logo
            self.done = True
        self.update(self._logo_rect())

    def set(self, text, value, now=True):
        """Show `text` and move the bar to `value` (0-1; it never goes back). `now`: drawn at once, for when
        this thread is about to be busy."""
        if text == self.text and abs(value - self.value) < 0.002 and not now:
            return
        self.text = text
        self.value = max(self.value, min(1.0, float(value)))
        self.repaint() if now else self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        card = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(card, 12, 12)
        p.fillPath(path, QColor(theme.BG_PANEL))
        p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
        p.drawPath(path)

        if self.frame is not None:
            r = self._logo_rect()
            p.drawPixmap(r.topLeft(), self.frame)
            if self.mac_logo is not None and not self.done:
                # Fade in the DermLab mark and subtitle as the star finishes drawing.
                remaining = self.movie.frameCount() - 1 - self.movie.currentFrameNumber()
                if 0 < remaining < 10:
                    p.save()
                    p.setOpacity(1 - remaining / 10)
                    p.drawPixmap(r.topLeft(), self.mac_logo)
                    p.restore()
        p.setPen(QColor(theme.TEXT_DIM))
        if sys.platform == "darwin":
            p.setFont(theme.font(13))
            for row, credit in enumerate(self.MAC_CREDITS):
                p.drawText(QRectF(0, 156 + row * 21, self.W, 20), Qt.AlignCenter, credit)
        else:
            p.setFont(theme.font(12))
            p.drawText(QRectF(0, 192, self.W, 20), Qt.AlignCenter, APP_FULL_NAME)

        x, w = self.MARGIN, self.W - 2 * self.MARGIN
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(x, self.H - 76, w, 18), Qt.AlignLeft | Qt.AlignVCenter, self.text)
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(x, self.H - 76, w, 18), Qt.AlignRight | Qt.AlignVCenter, f"{round(self.value * 100)}%")
        track = QRectF(x, self.H - 52, w, 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.BG_RAISED))
        p.drawRoundedRect(track, 2, 2)
        if self.value > 0:
            p.setBrush(QColor(theme.ACCENT_BRIGHT))
            p.drawRoundedRect(QRectF(x, track.y(), max(4.0, w * self.value), 4), 2, 2)
        p.setFont(theme.font(10))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(0, self.H - 34, self.W, 16), Qt.AlignCenter,
                   f"Version {APP_VERSION}")

    def fade_out(self, ms=220):
        """Fade away, then close."""
        self._fade = a = QPropertyAnimation(self, b"windowOpacity", self)
        a.setDuration(ms)
        a.setStartValue(1.0)
        a.setEndValue(0.0)
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.finished.connect(self.close)
        a.finished.connect(self.deleteLater)
        a.start()


# ---------------------------------------------------------------- the stages
# (key, text shown, modules imported, usual seconds before any are remembered)
STAGES = [
    ("libs", "Loading numerical tools", ("numpy", "scipy.ndimage", "PIL.Image", "shapely"), 0.5),
    ("openslide", "Loading slide readers", ("openslide",), 0.3),
    ("tiffslide", "Loading slide readers", ("tiffslide",), 1.2),
    ("wsidicom", "Loading slide readers", ("wsidicom",), 0.8),
    ("annotations", "Loading annotations", ("workbench.annotations",), 0.3),
    ("analysis", "Loading analysis tools", ("workbench.features", "workbench.tissue_model", "workbench.cells") + (("torch",) if sys.platform == "darwin" else ()), 0.6),
    ("interface", "Loading the interface", ("workbench.viewer", "workbench.panels", "workbench.app"), 0.5),
    ("window", "Building the window", (), 0.6),
    ("show", "Opening", (), 0.4),
]
OPTIONAL = {"openslide", "tiffslide", "wsidicom"}      # DIVA runs without these (slides.py copes)
SETTING = "startup/seconds"
INTRO_WAIT = 4.0       # at most this long (s) after the loading is done for the animation to finish


class Progress:
    """Moves the loading screen's bar through STAGES, each weighted by how long it took last time; within a
    stage it creeps on at the expected pace while this thread is free to draw."""

    def __init__(self, splash):
        self.splash = splash
        last = {}
        try:
            last = json.loads(QSettings(APP_NAME, APP_NAME).value(SETTING, "{}") or "{}")
        except Exception:
            pass
        self.weight = {}
        for k, _t, _m, d in STAGES:
            try:
                self.weight[k] = max(0.02, float(last.get(k, d)))
            except (TypeError, ValueError):
                self.weight[k] = d
        self.total = sum(self.weight.values())
        self.took, self.cur, self.t, self.text = {}, None, time.perf_counter(), ""
        self.begun = self.t

    def fraction(self, key):
        """The share of the wait before stage `key`."""
        keys = [k for k, *_ in STAGES]
        return sum(self.weight[k] for k in keys[:keys.index(key)]) / self.total

    def _end(self, at):
        if self.cur is not None:
            self.took[self.cur] = at - self.t
        self.cur = None

    def stage(self, key, at=None, now=True):
        """Start stage `key` (the one before it is done). `at`: when it started (perf_counter), if earlier."""
        at = time.perf_counter() if at is None else at
        self._end(at)
        self.cur, self.t = key, at
        self.text = next(t for k, t, *_ in STAGES if k == key)
        if self.splash is not None:
            self.splash.set(self.text, self.fraction(key), now=now)

    def tick(self):
        """Creep on within the current stage, at its expected pace, stopping short of the next."""
        if self.cur is None or self.splash is None:
            return
        f = min(1.0, (time.perf_counter() - self.t) / self.weight[self.cur])
        self.splash.set(self.text, self.fraction(self.cur) + 0.95 * f * self.weight[self.cur] / self.total,
                        now=False)

    def load(self):
        """The import stages, on a worker thread, while this (the interface) thread keeps the animation and the
        bar moving. Returns once they are done and the animation has finished (or INTRO_WAIT passed)."""
        notes, err = [], []                     # (stage key or "end", perf_counter) from the worker

        def work():
            try:
                for key, _text, mods, _d in STAGES:
                    if not mods:
                        continue
                    notes.append((key, time.perf_counter()))
                    for m in mods:
                        try:
                            importlib.import_module(m)
                        except Exception:
                            if m not in OPTIONAL:
                                raise
            except BaseException as e:          # noqa: BLE001  (raised again on this thread)
                err.append(e)
            notes.append(("end", time.perf_counter()))

        gc_on = gc.isenabled()
        gc.disable()                            # no collection on the worker: Qt objects must go on this thread
        worker = threading.Thread(target=work, name="DIVA startup", daemon=True)
        worker.start()
        seen, ended = 0, [None]
        loop = QEventLoop()

        def poll():
            nonlocal seen
            while seen < len(notes):
                key, at = notes[seen]
                seen += 1
                if key == "end":
                    self._end(at)
                    ended[0] = time.perf_counter()
                else:
                    self.stage(key, at, now=False)
            self.tick()
            intro_done = self.splash is None or self.splash.done
            if ended[0] is not None and (intro_done or time.perf_counter() - ended[0] > INTRO_WAIT):
                loop.quit()

        timer = QTimer()
        timer.setInterval(15)
        timer.timeout.connect(poll)
        timer.start()
        loop.exec()
        timer.stop()
        worker.join()
        if gc_on:
            gc.enable()
        if err:
            raise err[0]

    def say(self):
        """The session log: how long starting took, and where the time went."""
        try:
            from . import sessionlog
            total, inside = sessionlog.since_launch(), time.perf_counter() - self.begun
            parts = [f"{k} {v:.1f} s" for k, v in self.took.items()]
            if total is not None:
                parts.insert(0, f"Python and Qt {max(0.0, total - inside):.1f} s")
            parts.append(f"other (the intro too) {max(0.0, inside - sum(self.took.values())):.1f} s")
            sessionlog.log("start", f"ready {inside if total is None else total:.1f} s after launch: " + ", ".join(parts))
        except Exception:
            pass

    def finish(self):
        """The window is up: fill the bar, remember the times, fade the loading screen out."""
        def end():
            self._end(time.perf_counter())
            self.say()
            if len(self.took) == len(STAGES):
                try:
                    QSettings(APP_NAME, APP_NAME).setValue(
                        SETTING, json.dumps({k: round(v, 3) for k, v in self.took.items()}))
                except Exception:
                    pass
            if self.splash is not None:
                self.splash.set("Ready", 1.0)
                self.splash.raise_()
                QTimer.singleShot(120, self.splash.fade_out)
        QTimer.singleShot(60, end)                    # after the window's first paint


def main(argv=None):
    """`python -m workbench`: the loading screen, the rest of DIVA in stages, then the window."""
    argv = argv if argv is not None else sys.argv
    shield_children()
    if "--demo" in argv:
        # Keep all demo annotations, models and analyses out of Documents/DIVA.
        if mac_launcher():
            root = Path.home() / "Library/Application Support" / APP_NAME
        else:
            root = Path(__file__).resolve().parents[1] / ".local"
        os.environ["DIVA_DATA"] = str(root / "Demo")
        os.environ["DIVA_DEMO"] = "1"
    app = make_app(argv)
    try:
        from . import sessionlog
        sessionlog.start()
    except Exception:
        pass
    splash = Splash()
    splash.show()
    splash.start()
    for _ in range(3):                                # on screen before the loading starts
        app.processEvents()
    progress = Progress(splash)
    progress.load()
    from .app import run
    return run(argv, app=app, progress=progress)
