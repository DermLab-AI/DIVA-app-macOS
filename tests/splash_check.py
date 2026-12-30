"""The loading screen: up before the heavy libraries load; the intro animation keeps playing while they load (on a
worker thread), plays once and holds the finished emblem, sharp at the screen's scale; without the animation file
the still emblem shows; the bar only moves forward, through every stage, to 100%; the window opens and the loading
screen fades away; each stage's time is remembered and weights the bar next time; a missing optional slide reader doesn't stop startup. Starts DIVA the way `python -m workbench` does.
argv: project root [screenshot folder]."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_splash_")))
shots = Path(sys.argv[2]) if len(sys.argv) > 2 else None

from PySide6.QtCore import QSettings, QTimer  # noqa: E402

from workbench import startup  # noqa: E402
from workbench.branding import APP_NAME  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


heavy = ["openslide", "tiffslide", "wsidicom", "scipy", "shapely", "workbench.slides", "workbench.app", "cv2", "torch"]
check("the startup module loads none of the heavy libraries", not [m for m in heavy if m in sys.modules],
      [m for m in heavy if m in sys.modules])

settings = QSettings(APP_NAME, APP_NAME)
saved_before = settings.value(startup.SETTING)
settings.remove(startup.SETTING)

app = startup.make_app([sys.argv[0]])
splash = startup.Splash()
seen = []
grabbed = {}
orig_set = splash.set


def spy(text, value, now=True):
    orig_set(text, value, now)
    seen.append((text, splash.value))
    if text == "Loading slide readers" and "readers" not in grabbed:
        grabbed["readers"] = splash.grab()


import time  # noqa: E402

frames = []                                        # (frame number, time) as the animation plays
splash.movie.frameChanged.connect(lambda n: frames.append((n, time.perf_counter())))
splash.set = spy
splash.show()
splash.start()
for _ in range(3):
    app.processEvents()
check("the loading screen is on screen before the heavy libraries load",
      splash.isVisible() and "workbench.slides" not in sys.modules)

progress = startup.Progress(splash)
check("with no times remembered the bar uses the usual times",
      abs(progress.total - sum(d for *_x, d in startup.STAGES)) < 1e-9, progress.total)
t_load = time.perf_counter()
progress.load()
t_loaded = time.perf_counter()
check("after the loading stages the interface code is loaded", "workbench.app" in sys.modules)
during = [t for _n, t in frames if t_load <= t <= t_loaded]
gaps = [b - a for a, b in zip(during, during[1:])]
nominal = 0.030
late = [g for g in gaps if g > nominal + 0.1]
check("the animation keeps playing while DIVA loads (frames no more than 0.1 s late, at most 2 exceptions)",
      len(during) >= 40 and len(late) <= 2, (len(during), [round(g, 3) for g in sorted(gaps)[-5:]]))
last = splash.movie.frameCount() - 1
check("... it plays once and holds the finished emblem", splash.done and frames[-1][0] == last
      and [n for n, _t in frames].count(last) == 1, (splash.done, frames[-1][0], last))
dpr = splash.devicePixelRatioF()
check("... each frame is drawn at the screen's own pixels (no blurry or jagged rescaling)",
      splash.frame.width() == round(splash.LOGO * dpr) and splash.frame.devicePixelRatio() == dpr,
      (splash.frame.width(), splash.frame.devicePixelRatio(), dpr))
# The macOS port holds the complete two-line mark after the DIVA animation.
if sys.platform == "darwin":
    from workbench import icons
    check("the Mac splash credits the original author and port on separate lines",
          splash.accessibleDescription().splitlines() ==
          ["DIVA Courtesy of Daniel Martin", "macOS port courtesy of DermLab"])
    expected = icons.wordmark(splash.LOGO, dpr)
    check("the finished Mac splash shows the two-line Apple Silicon logo",
          not expected.isNull() and splash.frame.toImage() == expected.toImage()
          and abs(splash.frame.height() / dpr - splash.LOGO_H) <= 1)
if shots is not None:
    splash.grab().save(str(shots / "splash_finished_intro.png"))

state = {}

t_run = [None]


def look(tries=0):
    from PySide6.QtWidgets import QApplication
    wins = [w for w in QApplication.topLevelWidgets() if type(w).__name__ == "MainWindow"]
    state["win_visible"] = bool(wins) and wins[0].isVisible()
    state["splash_gone"] = not splash.isVisible() if _alive(splash) else True
    state["after_s"] = round(time.perf_counter() - t_run[0], 2)
    if not state["splash_gone"] and tries < 80:
        QTimer.singleShot(100, lambda: look(tries + 1))
        return
    if shots is not None and wins:
        wins[0].grab().save(str(shots / "splash_after_window.png"))
    app.quit()


def _alive(w):
    try:
        w.isVisible()
        return True
    except RuntimeError:
        return False


QTimer.singleShot(0, look)                       # runs once the event loop starts: the window is up
from workbench.app import run  # noqa: E402
t_run[0] = time.perf_counter()
run([sys.argv[0]], app=app, progress=progress)

texts = [t for t, _v in seen]
values = [v for _t, v in seen]
check("the bar only moves forward", all(b >= a for a, b in zip(values, values[1:])), values)
check("... and ends at 100%", values and values[-1] == 1.0, values[-1:] if values else None)
def runs(xs):
    return [x for i, x in enumerate(xs) if i == 0 or xs[i - 1] != x]


check("every stage is shown in order, ending with Ready",
      runs(texts) == runs([t for _k, t, *_r in startup.STAGES] + ["Ready"]), runs(texts))
check("the window opens and the loading screen fades away", state.get("win_visible") and state.get("splash_gone"),
      state)
took = json.loads(QSettings(APP_NAME, APP_NAME).value(startup.SETTING, "{}") or "{}")
check("each stage's time is remembered", set(took) == {k for k, *_r in startup.STAGES}
      and all(v >= 0 for v in took.values()), took)
p2 = startup.Progress(None)
check("... and weights the bar next time", abs(p2.total - sum(max(0.02, v) for v in took.values())) < 1e-6
      and abs(p2.fraction("window") - sum(max(0.02, took[k]) for k, *_r in startup.STAGES[:7]) / p2.total) < 1e-6)
QSettings(APP_NAME, APP_NAME).setValue(startup.SETTING, "not json")
check("a damaged remembered value falls back to the usual times",
      abs(startup.Progress(None).total - sum(d for *_x, d in startup.STAGES)) < 1e-9)

old = startup.STAGES
intro = startup.INTRO
startup.INTRO = Path(tempfile.gettempdir()) / "no_such_intro.webp"
still = startup.Splash()
startup.INTRO = intro
check("without the animation file the still emblem shows", still.done and still.frame is not None
      and not still.frame.isNull())
still.deleteLater()

startup.STAGES = [("x", "Loading slide readers", ("no_such_reader_lib",), 0.1)]
startup.OPTIONAL = startup.OPTIONAL | {"no_such_reader_lib"}
try:
    startup.Progress(None).load()
    ok = True
except Exception as e:  # noqa: BLE001
    ok = repr(e)
startup.STAGES = old
check("a missing optional slide reader doesn't stop startup", ok is True, ok)

from workbench import dialogs, gpu  # noqa: E402
check("gpu.choose_adapter and dialogs.set_app_id still there (moved to startup)",
      gpu.choose_adapter is startup.choose_adapter and dialogs.set_app_id is startup.set_app_id)

if shots is not None and "readers" in grabbed:
    grabbed["readers"].save(str(shots / "splash_loading.png"))

if saved_before is None:
    QSettings(APP_NAME, APP_NAME).remove(startup.SETTING)
else:
    QSettings(APP_NAME, APP_NAME).setValue(startup.SETTING, saved_before)

ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
