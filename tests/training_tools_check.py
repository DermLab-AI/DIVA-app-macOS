"""The training tools (training_tools.py) without downloading PyTorch: a small package server on this computer stands
in for pytorch.org and PyPI, with a made-up torch in it. Which build a card gets; the Train tab saying what is missing,
only for the model types that need it; installing (progress, the environment there only once PyTorch has run), a driver
too old, a package that can't be had, Cancel; the same
run by the installer, without a window; the models that come with the installed DIVA. argv: project root."""
import os
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, sys.argv[1])
TMP = Path(tempfile.mkdtemp(prefix="diva_tools_"))
os.environ["DIVA_DATA"] = str(TMP / "data")
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import align, features, resources, theme, tissue_model, training_tools as tt  # noqa: E402
from workbench.app import MainWindow  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait_for(cond, limit=60):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        loop = QEventLoop(); QTimer.singleShot(30, loop.quit); loop.exec()
    return cond()


# ---------------------------------------------------------------- the stand-in package server
TORCH = '''
class _T:
    def __getattr__(self, n): return _T()
    def __call__(self, *a, **k): return _T()
    def __float__(self): return 0.0
device = randn = _T()
nn = _T()
class cuda:
    @staticmethod
    def get_device_name(d): return "Made-up card"
'''


def wheel(name, version, code, pad=0):
    f = TMP / f"{name}-{version}-py3-none-any.whl"
    info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr(f"{name}/__init__.py", code)
        z.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        z.writestr(f"{info}/RECORD", "")
        if pad:
            z.writestr(f"{name}/pad.bin", os.urandom(pad))
    return f.read_bytes()


WHEELS = {"/whl/cu126/torch/": ("torch-2.14.1%2Bcu126-py3-none-any.whl", wheel("torch", "2.14.1+cu126", TORCH, 6_000_000)),
          "/simple/numpy/": ("numpy-2.0-py3-none-any.whl", wheel("numpy", "2.0", "")),
          "/simple/onnx/": ("onnx-1.0-py3-none-any.whl", wheel("onnx", "1.0", ""))}
SLOW = [0.0]


class Index(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        page = WHEELS.get(self.path)
        body = next((b for k, (n, b) in WHEELS.items() if self.path == k + n), None)
        if page:
            body = f'<!DOCTYPE html><html><body><a href="{self.path}{page[0]}">{page[0].replace("%2B", "+")}</a></body></html>'.encode()
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "text/html" if page else "application/octet-stream")
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        try:
            for k in range(0, len(body or b""), 200_000):
                self.wfile.write(body[k:k + 200_000])
                time.sleep(SLOW[0])
        except OSError:
            pass                                             # canceled


srv = ThreadingHTTPServer(("127.0.0.1", 0), Index)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"

# ---------------------------------------------------------------- which build, what is missing
real = tt.card()
if any("nvidia" in g[1].lower() for g in resources.gpus()):
    check("the NVIDIA card's name, driver and compute capability are read", real and real[1] > (300, 0) and real[2] >= 3, real)
else:
    print("SKIP the NVIDIA card's name, driver and compute capability are read: none here")
check("older cards and up to RTX 40 get cu126, RTX 50 a newer build", [tt.build_for(c) for c in (5.0, 7.5, 8.9, 12.0)]
      == ["cu126", "cu126", "cu126", "cu130"])
check("the packages are requirements-train.txt's, PyTorch in that build",
      "torch==2.14.1+cu130" in tt.packages("cu130") and {"numpy", "onnx"} <= set(tt.packages("cu130")), tt.packages("cu130"))

tt.ENV = TMP / ".venv-train"
tt._own = False
if tt.MAC:
    check("the missing Mac backend is described as Apple Metal", "Apple Metal" in tt.missing())
    tt.MAC = False  # exercise the Windows installer with its simulated GPUs below
tt.TORCH_INDEX, tt.PYPI, tt.BIG = BASE + "/whl", BASE + "/simple", 1_000_000
gpus = resources.gpus()
resources._gpus = [(0, "NVIDIA GeForce RTX 4070", 12 << 30)]
check("without them, a computer with an NVIDIA card says what is missing", "one-time setup" in (tt.missing() or ""), tt.missing())
check("... and training falls back on DIVA's own Python", tissue_model.train_python() == sys.executable)
resources._gpus = [(0, "AMD Radeon RX 7800", 16 << 30)]
check("without an NVIDIA card it says one is needed", "NVIDIA graphics card" in (tt.missing() or ""), tt.missing())

# ---------------------------------------------------------------- the Train tab
def picture(name):
    if len(sys.argv) > 2:
        wait_for(lambda: False, 0.4)                         # (its rows settle first)
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        tab.grab().save(str(Path(sys.argv[2]) / f"training_tools_{name}.png"))


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show()
tab = win.tools.ai
win.tools.tabs.setCurrentWidget(tab)
box = tab.tools_box
tab.new_model("phenotype")
check("no NVIDIA card: the top of the page says so, no download offered, Start grayed", box.isVisible()
      and "NVIDIA" in box.title.text() and not box.btn.isVisible() and tab.status.text() == "Can't train here"
      and not tab.train_btn.isEnabled() and "NVIDIA graphics card" in tab.ready_hint.text(), tab.ready_hint.text())
picture("no_card")
tab.close_model(); tab.choose_type()
cards = tab.cards
check("... the types it can't train are grayed out before one is made, with why on them",
      [k for k, c in cards.items() if not c.isEnabled()] == ["deep", "phenotype"]
      and "NVIDIA" in cards["deep"].note.text() and cards["quick"].isEnabled(), cards["deep"].note.text())
picture("choose_no_card")
resources._gpus = [(0, "NVIDIA GeForce RTX 4070", 12 << 30)]
tab._refresh_state()
check("with one: the types say they need a download, and can be picked", all(c.isEnabled() for c in cards.values())
      and "2.6 GB" in cards["deep"].note.text() and "2.6 GB" in cards["phenotype"].note.text()
      and "seconds" in cards["quick"].note.text(), cards["deep"].note.text())
picture("choose")
cards["phenotype"].click()
check("... picking one opens it with the setup at the top of the page", tab.is_phenotype() and box.isVisible()
      and box.btn.isVisible() and box.btn.text() == "Download" and tab.status.text() == "Needs setup"
      and box.mapTo(tab, box.rect().bottomLeft()).y() < tab.classes_step.mapTo(tab, tab.classes_step.rect().topLeft()).y())
check("... and all that is missing said at once", "one-time setup" in tab.ready_hint.text()
      and "painted classes" in tab.ready_hint.text(), tab.ready_hint.text())
picture("setup")
tab.new_model("quick")
check("... not for an area classifier, which doesn't need them", not box.isVisible()
      and "setup" not in tab.ready_hint.text(), tab.ready_hint.text())
tab.new_model("deep")
check("... and for area segmentation", box.isVisible())

said, seen = [], []
box.message.connect(said.append)
part = tt.ENV.with_name(".venv-train.part")


def install(card, on_start=None):
    said.clear(); seen.clear()
    tt.card = lambda: card
    box.btn.click()
    job = box.job
    if job is not None:
        job.progress.connect(lambda t, f: seen.append((t, f)))
        if on_start:
            on_start()
    wait_for(lambda: box.job is None)


install(("GeForce GTX 1080", (470, 5), 6.1))
check("a driver too old: said so, nothing left behind", any("driver is too old" in s and "560.76" in s for s in said)
      and not tt.ENV.exists() and not part.exists() and box.btn.isEnabled(), said)
install(("GeForce RTX 5070", (591, 10), 12.0))
check("a package that can't be had: said so, nothing left behind", any("didn't finish" in s for s in said)
      and box.btn.text() == "Try again" and not tt.ENV.exists() and not part.exists(), said)

SLOW[0] = 0.4
bar = []
install(("GeForce RTX 4070", (591, 10), 8.9),
        lambda: (wait_for(lambda: any("Downloading" in t and f > 0 for t, f in seen)), picture("installing"),
                 bar.append((win.st_jobs.isVisible(), win.st_jobs.text())), box.cancel_btn.click()))
check("the status bar shows how far it is, from any tab, and clears", bar and bar[0][0] and "One-time setup" in bar[0][1]
      and not win.st_jobs.isVisible(), bar)
check("Cancel while it downloads: stopped, nothing left behind, the button back", not said and not tt.ENV.exists()
      and not part.exists() and box.btn.text() == "Download" and box.btn.isVisible(), said)
SLOW[0] = 0.02
install(("GeForce RTX 4070", (591, 10), 8.9))
fr = [f for t, f in seen if t.startswith("Downloading ") and f >= 0]
check("installing: the download's progress rises to its end", len(fr) > 3 and fr == sorted(fr) and fr[-1] > 0.95, fr[-3:])
check("installed: the environment is there with PyTorch in it, the unfinished copy gone", tt.python() is not None
      and any(tt.ENV.glob("**/site-packages/torch/__init__.py")) and not part.exists(), said)
check("... said, the box gone, training uses it", len(said) == 1 and said[0].startswith("Setup finished") and not box.isVisible()
      and tissue_model.train_python() == tt.python() and tt.missing() is None, said)

# ---------------------------------------------------------------- run by the installer, without a window
def installer(card, stop_when=None):
    """training_tools.main as the installer runs it: (exit code, every line the installer could read)."""
    d = Path(tempfile.mkdtemp(prefix="setup_", dir=TMP))
    said, stop, seen, code = d / "said", d / "stop", [], []
    tt.card = lambda: card
    t = threading.Thread(target=lambda: code.append(tt.main(str(said), str(stop))), daemon=True)
    t.start()
    while t.is_alive() or not seen or said.read_text(encoding="utf-8") != seen[-1]:
        try:
            line = said.read_text(encoding="utf-8")
        except OSError:                                      # (not there yet, or just being replaced)
            line = ""
        if line and (not seen or line != seen[-1]):
            seen.append(line)
        if stop_when and stop_when(line):
            stop.write_bytes(b"")
        time.sleep(0.02)
    return code[0], seen


import shutil  # noqa: E402
tt.FAILED = TMP / "setup-training.log"
shutil.rmtree(tt.ENV)
SLOW[0] = 0.02
code, seen = installer(("GeForce RTX 4070", (591, 10), 8.9))
far = [int(x.split("|")[0]) for x in seen if "Downloading " in x and not x.startswith("-1")]
check("in the installer: it says how far it is and ends with done", code == 0 and seen[-1] == "done|" and len(far) > 3
      and far == sorted(far) and tt.python() is not None and not tt.FAILED.exists(), (code, seen[-3:]))
shutil.rmtree(tt.ENV)
SLOW[0] = 0.4
code, seen = installer(("GeForce RTX 4070", (591, 10), 8.9), lambda x: "Downloading " in x and not x.startswith("-1"))
check("... Skip stops it, with nothing left behind", code == 1 and seen[-1] == "failed|Canceled" and not tt.ENV.exists()
      and not part.exists() and not tt.FAILED.exists(), seen[-2:])
code, seen = installer(("GeForce GTX 1080", (470, 5), 6.1))
check("... a failure says why", code == 1 and seen[-1].startswith("failed|The NVIDIA driver is too old"), seen[-1])
from workbench import sessionlog  # noqa: E402
logged, kept_log = [], sessionlog.log
sessionlog.log = lambda kind, text: logged.append(text)
tt.note_failed(); tt.note_failed()
sessionlog.log = kept_log
check("... and DIVA notes it in its session log, once", len(logged) == 1 and "driver is too old" in logged[0]
      and not tt.FAILED.exists(), logged)

# ---------------------------------------------------------------- models that come with the installed DIVA
mine = TMP / "models" / features.BUNDLED.name
kept = features.BUNDLED
features.BUNDLED = mine
check("run from the source, the backbone is in the data folder", features.model_path().parent.parent == TMP / "data")
mine.parent.mkdir(); mine.write_bytes(b"x")
check("installed, the one that came with DIVA is used", features.model_path() == mine and features.ensure_model() == mine)
features.BUNDLED = kept
check("the alignment's networks are looked for in DIVA's own folder first", align.WEIGHTS.parent.name == "models")

resources._gpus = gpus
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if not ok else ""))
from leave import leave  # noqa: E402
leave(0 if all(ok for _n, ok, _i in res) else 1)
