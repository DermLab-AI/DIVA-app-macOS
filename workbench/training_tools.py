"""The training tools: PyTorch with CUDA in an environment of its own, .venv-train in DIVA's folder. Area segmentation
and cell phenotyping train with it (tissue_model.train_python). It is large and only for NVIDIA graphics cards, so
DIVA comes without it: the installer (when chosen there: main(), run as a program) or the Train tab's One-time setup
downloads it from pytorch.org and PyPI.

It is made under another name (.venv-train.part) and gets its real one only once PyTorch has run on the card, so a
canceled or failed install never looks finished. requirements-train.txt lists what goes in it."""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFrame, QProgressBar, QSizePolicy, QVBoxLayout

from . import resources, sessionlog
from .widgets import OneLine, button, label

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-train"
LIST = ROOT / "requirements-train.txt"
FAILED = ROOT / "setup-training.log"         # why the installer's setup didn't finish: DIVA notes it in its session log
KINDS = ("deep", "phenotype")               # the model types that train with it
TORCH_INDEX, PYPI = "https://download.pytorch.org/whl", "https://pypi.org/simple"
# PyTorch's builds: the first compute capability each is for, and the NVIDIA driver it needs. cu126 is the last for
# Maxwell, Pascal and Volta cards and runs on everything up to RTX 40; RTX 50 cards (12.0) need a newer one.
BUILDS = {"cu126": (0, (560, 76)), "cu130": (10, (580, 0))}
DOWNLOAD_GB = 2.6                           # what there is to download, as the interface says it
ROOM_GB = 9                                 # free on the disk to install: the download, then unpacked beside it
BIG = 100e6                                 # bytes: a download shown with how far it is (PyTorch's; the rest is quick)
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
# run with the new environment: PyTorch really works on this card (a card too old or a driver too old fails here)
CHECK = ("import torch; d = torch.device('cuda'); m = torch.nn.Conv2d(3, 4, 3).to(d); "
         "float(m(torch.randn(2, 3, 16, 16, device=d)).sum()); print(torch.cuda.get_device_name(d))")


def _env_python(env):
    return env / "Scripts" / "python.exe" if os.name == "nt" else env / "bin" / "python"


def python():
    """The training environment's Python, or None without one."""
    p = _env_python(ENV)
    return str(p) if p.exists() else None


MAC = sys.platform == 'darwin'
_own = None


def ready():
    """Training uses Apple Metal on macOS and CUDA on Windows."""
    global _own
    if python():
        return True
    if _own is None:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        lib = Path(spec.origin).parent / "lib" if spec and spec.origin else None
        if MAC and lib:
            import torch
            _own = torch.backends.mps.is_available()
        else:
            _own = bool(lib and any(lib.glob("*torch_cuda*")))
    return _own


def nvidia():
    """This computer has an NVIDIA graphics card."""
    return any("nvidia" in name.lower() for _i, name, _mem in resources.gpus())


def missing():
    """Why this computer can't train the KINDS yet (None when it can)."""
    if ready():
        return None
    if MAC:
        return "Training needs PyTorch with Apple Metal support"
    return "Finish the one-time setup" if nvidia() else "Training needs an NVIDIA graphics card"


def card():
    """(name, driver as numbers, compute capability) of the NVIDIA card, from its driver's own nvidia-smi: the newest
    with several, None without."""
    exe = shutil.which("nvidia-smi") or str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" /
                                            "nvidia-smi.exe")
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    cards = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            cards.append((p[0], tuple(int(x) for x in p[1].split(".")), float(p[2])))
        except (IndexError, ValueError):
            continue
    return max(cards, key=lambda c: c[2], default=None)


def build_for(cap):
    """PyTorch's build for a card of this compute capability."""
    return max((b for b, (first, _d) in BUILDS.items() if cap >= first), key=lambda b: BUILDS[b][0])


def packages(build):
    """requirements-train.txt's packages, PyTorch in `build`."""
    lines = (x.split("#")[0].strip() for x in LIST.read_text(encoding="utf-8").splitlines())
    return [re.sub(r"\+cu\d+$", f"+{build}", x) for x in lines if x]


class Install(QObject):
    """Makes the training environment, on a thread of its own. Signals arrive on the interface thread."""
    progress = Signal(str, float)           # what it is doing, and how far (0 to 1; -1: not known)
    finished = Signal(str)                  # the graphics card's name
    failed = Signal(str)                    # why ("Canceled" when stopped)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.part = ENV.with_name(ENV.name + ".part")
        self.proc = None
        self.tail = []                      # the last lines pip wrote, for the session log
        self._cancel = threading.Event()

    def start(self):
        threading.Thread(target=self._run, name="training-tools", daemon=True).start()

    def cancel(self):
        self._cancel.set()
        p = self.proc
        if p is not None and p.poll() is None:
            if os.name == "nt":             # (what it started too)
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                               creationflags=NO_WINDOW)
            else:
                p.kill()

    def abandon(self):
        """DIVA is closing: stop, and have Windows remove what is there once nothing uses it."""
        self.cancel()
        if os.name == "nt" and self.part.exists():
            subprocess.Popen(f'cmd /c ping -n 4 127.0.0.1 >nul & rmdir /s /q "{self.part}"', creationflags=NO_WINDOW)

    def _call(self, args, on_line=None):
        """Run it to its end, each line it prints to `on_line`; its output. An error with why when it fails."""
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1")
        lines = []
        if self._cancel.is_set():
            raise InterruptedError
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                     encoding="utf-8", errors="replace", creationflags=NO_WINDOW, cwd=str(ROOT))
        with self.proc.stdout:
            for line in self.proc.stdout:
                line = line.rstrip()
                if not (on_line and on_line(line)):
                    lines.append(line)
                    self.tail = lines[-30:]
        code = self.proc.wait()
        if self._cancel.is_set():
            raise InterruptedError
        if code:
            why = next((x for x in reversed(lines) if x.startswith("ERROR:")), lines[-1] if lines else "")
            raise RuntimeError(why.removeprefix("ERROR:").strip() or f"stopped (code {code})")
        return lines

    def _run(self):
        try:
            name = self._install()
        except InterruptedError:
            self._remove(self.part)
            self.failed.emit("Canceled")
        except Exception as e:
            sessionlog.log("job", f"training tools: {e}\n" + "\n".join(self.tail))
            self._remove(self.part)
            self.failed.emit(str(e))
        else:
            sessionlog.log("job", f"training tools installed ({name})")
            self.finished.emit(name)

    def _install(self):
        self.progress.emit("Checking the graphics card…", -1)
        c = card()
        if c is None:
            raise RuntimeError("Can't read the NVIDIA card: update its driver, then try again")
        name, driver, cap = c
        build = build_for(cap)
        need = BUILDS[build][1]
        if driver < need:
            raise RuntimeError(f"The NVIDIA driver is too old ({'.'.join(map(str, driver))}): update it to "
                               f"{'.'.join(map(str, need))} or newer")
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < ROOM_GB:
            raise RuntimeError(f"Needs about {ROOM_GB} GB free on the disk ({free:.0f} GB now)")
        sessionlog.log("job", f"training tools: installing PyTorch {build} for {name} (driver {driver}, {cap})")
        self.progress.emit("Preparing…", -1)
        self._remove(self.part)
        own = Path(sys.executable).with_name("python.exe" if os.name == "nt" else "python")
        self._call([str(own if own.exists() else sys.executable), "-I", "-m", "venv", str(self.part)])
        py = str(_env_python(self.part))

        def line(text):
            m = re.match(r"Progress (\d+) of (\d+)", text)
            if m:
                done, total = int(m.group(1)), int(m.group(2))
                if total > BIG:
                    self.progress.emit(f"Downloading {done / 1e9:.1f} of {total / 1e9:.1f} GB", done / total)
                return True
            if text.startswith("Installing collected packages"):
                self.progress.emit("Installing (a few minutes)…", -1)
        self.progress.emit("Downloading…", -1)
        index = ["--index-url", f"{TORCH_INDEX}/{build}"] + (["--extra-index-url", PYPI] if PYPI else [])
        self._call([py, "-I", "-m", "pip", "install", "--no-cache-dir", "--no-input", "--disable-pip-version-check",
                    "--only-binary=:all:", "--progress-bar", "raw", *packages(build), *index], line)
        self.progress.emit("Testing it on the graphics card…", -1)
        out = self._call([py, "-I", "-c", CHECK])
        self._remove(ENV)                               # (one without a working Python in it: see python())
        for k in range(20):                             # (a virus scanner may still be reading the new files)
            try:
                self.part.rename(ENV)
                break
            except OSError:
                if k == 19:
                    raise
                time.sleep(1)
        return out[-1] if out else name

    @staticmethod
    def _remove(folder):
        for _k in range(10):
            if not folder.exists():
                return
            shutil.rmtree(folder, ignore_errors=True)
            if folder.exists():
                time.sleep(0.5)


class ToolsBox(QFrame):
    """The one-time setup, at the top of a model that needs the training tools until they are here: what it takes, the
    button that downloads them and how far that is. On a computer without an NVIDIA card it says so instead.
    `changed`: installed, or stopped trying. `working`: how far it is ("" when it isn't), for the status bar."""
    changed = Signal()
    message = Signal(str)
    working = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("setupBox")
        self.job = None
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 11, 12, 12)
        v.setSpacing(6)
        self.title = label("", "cardName")
        self.about = label("", "dim", wrap=True)
        v.addWidget(self.title)
        v.addWidget(self.about)
        self.status = OneLine("dim")
        self.status.hide()
        v.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.hide()
        v.addWidget(self.bar)
        v.addSpacing(2)
        self.btn = button("Download", primary=True)
        self.cancel_btn = button("Cancel")
        for b in (self.btn, self.cancel_btn):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumWidth(0)
            v.addWidget(b)
        self.btn.setToolTip(f"Download\nPyTorch, from pytorch.org. Needs {ROOM_GB} GB free on the disk")
        self.btn.clicked.connect(self.start)
        self.cancel_btn.clicked.connect(self._stop)
        self.cancel_btn.hide()
        self.hide()

    def show_for(self, kind, trained=False):
        """Shown for a model type that needs the tools while they aren't here."""
        need = kind in KINDS and not ready()
        self.setVisible(need or self.job is not None)
        if need and self.job is None and not nvidia():
            self.title.setText(missing())
            self.about.setText("This computer can run the model, but not train it." if trained else
                               "This computer can't train this type of model.")
            self.btn.hide()
        elif self.isVisibleTo(self.parentWidget()):
            self.title.setText("One-time setup")
            self.about.setText(f"Training needs a {DOWNLOAD_GB:g} GB download. You can keep working meanwhile.")
            self.btn.setVisible(self.job is None)

    def start(self):
        """Download and install them."""
        if self.job is not None:
            return
        self.job = job = Install(self)
        job.progress.connect(self._progress)
        job.finished.connect(lambda name: self._ended("Setup finished: this computer can train now", True))
        job.failed.connect(lambda why: self._ended("" if why == "Canceled" else f"Setup didn't finish: {why}"))
        self.btn.hide()
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()
        self._progress("Starting…", -1)
        self.changed.emit()
        job.start()

    def _stop(self):
        if self.job is not None:
            self.cancel_btn.setEnabled(False)
            self.status.setText("Canceling…")
            self.job.cancel()

    def _progress(self, text, frac):
        self.status.setText(text)
        self.status.show()
        self.bar.setRange(0, 0 if frac < 0 else 1000)
        self.bar.setValue(int(max(frac, 0) * 1000))
        self.bar.show()
        self.working.emit("One-time setup" + (f", {frac * 100:.0f}%" if frac >= 0 else ""))

    def _ended(self, text, done=False):
        self.job = None
        self.bar.hide()
        self.cancel_btn.hide()
        self.btn.setText("Download" if done or not text else "Try again")
        self.btn.show()
        self.status.setText("" if done else text)
        self.status.setVisible(bool(text) and not done)
        self.working.emit("")
        if text:
            self.message.emit(text)
        self.changed.emit()

    def close_down(self):
        """DIVA is closing."""
        if self.job is not None:
            self.job.abandon()


# ---- in the installer
def note_failed():
    """What the installer's setup left when it didn't finish, into the session log (once)."""
    try:
        text = FAILED.read_text(encoding="utf-8", errors="replace")
        FAILED.unlink()
    except OSError:                         # (not there: the usual case)
        return
    sessionlog.log("job", "training tools: the setup in the installer didn't finish:\n" + text.strip())


def main(said, stop):
    """The setup without DIVA's window, for the installer. The file `said` always holds how far it is, one line:
    "<0-1000, or -1 when not known>|<what it is doing>", at the end "done|" or "failed|<why>". It stops when the file
    `stop` appears."""
    said, stop = Path(said), Path(stop)
    ended = threading.Event()

    def say(first, text):
        part = said.with_name(said.name + ".part")
        for _k in range(20):
            try:
                part.write_text(f"{first}|{text}", encoding="utf-8")
                os.replace(part, said)
                return
            except OSError:                 # (the installer is just reading it)
                time.sleep(0.05)

    job = Install()
    why = []
    job.progress.connect(lambda text, frac: say(int(frac * 1000) if frac >= 0 else -1, text))
    job.failed.connect(why.append)

    def watch():
        while not ended.wait(0.2):
            if stop.exists():
                job.cancel()
                return
    threading.Thread(target=watch, name="stop", daemon=True).start()
    job._run()
    ended.set()
    if not why:
        say("done", "")
    else:
        if why[0] != "Canceled":
            try:
                FAILED.write_text(why[0] + "\n" + "\n".join(job.tail), encoding="utf-8")
            except OSError:
                pass
        say("failed", why[0])
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
