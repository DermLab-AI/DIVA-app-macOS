"""What the session log says about AI jobs, with failures made on purpose: a graphics card that can't start a model
(the reason, then the processor), a job that fails (the full error), one that is stopped (no failure), a trainer that
stops (everything it said), where an embedding run's time went, and Windows' own events. No window, no real data.
argv: project root."""
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_joblog_")
from PySide6.QtCore import QCoreApplication  # noqa: E402

from workbench import features, nuclei, resources, sessionlog, tissue_model as tm  # noqa: E402
from workbench.slides import RealSlide  # noqa: E402

app = QCoreApplication([])
res, LOG = [], []
write_log = sessionlog.log
sessionlog.log = lambda kind, text: LOG.append((kind, text))


def check(name, ok, info=""):
    res.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if not ok else ""), flush=True)


def said(kind, *parts):
    return [t for k, t in LOG if k == kind and all(p in t for p in parts)]


slide = RealSlide(next((Path(sys.argv[1]) / "data").rglob("CMU-1-Small-Region.svs")))
ort = resources.onnxruntime()
make = ort.InferenceSession


def no_card(data, opts=None, providers=(), **kw):
    if any("Dml" in str(p) for p in providers):
        raise RuntimeError("DXGI_ERROR_DEVICE_REMOVED 887A0005")
    return make(data, opts, providers=list(providers), **kw)


if "DmlExecutionProvider" in ort.get_available_providers():
    with patch.object(ort, "InferenceSession", no_card), patch.object(sessionlog, "system_trouble") as looked:
        _s, dev = tm.encoder()
        nuclei.session(nuclei.DEFAULT)
        check("the card can't start a model: it runs on the processor and the log says why",
              dev == "CPU" and len(said("gpu", "using the processor", "887A0005")) == 2 and looked.called, LOG)
    tm._sess = None
    nuclei._sess.clear()

job, failed = nuclei.NucleiJob(nuclei.DEFAULT, slide, (0, 0, 400, 400)), []
job.failed.connect(failed.append)
with patch.object(nuclei, "detect_tile", side_effect=ValueError("made on purpose")), \
        patch.object(sessionlog, "system_trouble"):
    job._run()
check("a failed job: short for the person, the full error in the log", failed == ["made on purpose"] and
      said("FAILED", slide.name, "Traceback", "ValueError: made on purpose", "in detect"), LOG[-2:])

n = len(said("FAILED"))
job, failed = nuclei.NucleiJob(nuclei.DEFAULT, slide, (0, 0, 400, 400)), []
job.failed.connect(failed.append)
job.cancel()
job._run()
check("a stopped job isn't logged as a failure", failed == ["Canceled"] and len(said("FAILED")) == n, failed)

# Run the real trainer without site packages. It must fail even on a training-capable machine.
start_process = tm.subprocess.Popen
with patch.object(tm.subprocess, "Popen", lambda args, **kw: start_process([args[0], "-S", *args[1:]], **kw)):
    t = tm.DeepTrainer(2, 10, lambda d: None)
    try:
        t.result()
        why = ""
    except RuntimeError as e:
        why = str(e)
    finally:
        t.close()
check("a trainer that stops: all it said is in the log", why and said("job", "trainer stopped (code", why.split(":")[-1].strip()), (why, LOG[-2:]))

if features.model_path().exists() or (Path.home() / "Documents/DIVA/models" / features.BUNDLED.name).exists():
    model = features.model_path() if features.model_path().exists() else \
        Path.home() / "Documents/DIVA/models" / features.BUNDLED.name
    job, done = features.PcaJob([slide], ["joblog-small"]), []
    job.finished.connect(done.append)
    job.failed.connect(done.append)
    with patch.object(features, "ensure_model", lambda say=None: model):
        job._run()
    line = " ".join(said("job", "PCA colors steps"))
    check("an embedding run: what it did, how long, and where the time went", isinstance(done[0], dict)
          and said("job", "PCA colors: 1 slides (1 embedded now") and all(k in line for k in (
              "loading the model", "running the model", "working out the result")), (done, LOG[-3:]))

if sys.platform == "win32":
    xml = ("<Event xmlns='x'><System><Provider Name='Display'/><EventID Qualifiers='0'>4101</EventID>"
           "<TimeCreated SystemTime='2026-01-02T03:04:05.6Z'/></System></Event>")
    with patch("subprocess.run", return_value=type("R", (), {"stdout": xml * 2})()):
        sessionlog._read_events(15)
    check("Windows' events in plain words", said("windows", "graphics driver stopped responding", "2x"), LOG[-1])
    sessionlog._read_events(15)
    check("... and read from the real event log without an error", "couldn't" not in LOG[-1][1], LOG[-1])
    sessionlog._trouble_at[0] = -1e9
    with patch.object(sessionlog, "_read_events") as read:
        for _ in range(3):
            sessionlog.system_trouble()
        for th in threading.enumerate():
            if th.name == "windows-events":
                th.join(5)
        check("... at most once a minute", read.call_count == 1, read.call_count)

# time no step accounts for: the log says where the thread was
def forgotten():
    time.sleep(2.3)


import time  # noqa: E402

resources.steps_begin()
with resources.timed("a step"):
    time.sleep(0.3)
forgotten()
line = resources.steps_text(resources.steps_end(), 2.6)
check("time in no step: where it went", "a step 0.3 s" in line and "other 2.3 s (at: " in line and "forgotten" in line
      and "timed" not in line, line)
resources.steps_begin()
check("... and nothing extra when it is short", resources.steps_text(resources.steps_end(), 0.5) == "other 0.5 s")

# the log's own file: a drive that stops answering doesn't hold up the window; a crash finds the last line written
class Stuck:
    text, hang = "", 0.0

    def write(self, s):
        time.sleep(self.hang)
        self.text += s

    def flush(self):
        pass


f = sessionlog._file = Stuck()
threading.Thread(target=sessionlog._write, daemon=True).start()
write_log("test", "first")
check("a line is in the file when log() returns", "first" in f.text, f.text)
t0 = time.perf_counter()
for i in range(200):
    write_log("test", f"line {i}")
each = (time.perf_counter() - t0) / 200
check("... and that costs next to nothing", each < 0.003, each)
f.hang, worst, t00 = 2.0, 0.0, time.perf_counter()
for i in range(20):
    t0 = time.perf_counter()
    write_log("test", f"stuck {i}")
    worst = max(worst, time.perf_counter() - t0)
took = time.perf_counter() - t00
f.hang = 0.0
ok = sessionlog.flush(6)
check("a drive stuck for 2 s: no line waits long, none is lost, in order", ok and worst < 0.2 and took < 0.5
      and [x.split("stuck ")[1] for x in f.text.splitlines() if "stuck " in x] == [str(i) for i in range(20)],
      (ok, worst, took))
check("... and the log says so", said("drive", "writing this log took"), LOG[-1])
sessionlog._file = None
import subprocess  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, "-c", "import os, sys; sys.path.insert(0, sys.argv[1])\n"
                    "from workbench import sessionlog as s\ns.start(); s.log('test', 'the last words')\n"
                    "import ctypes; ctypes.string_at(0)", sys.argv[1]],
                   env={**os.environ, "DIVA_DATA": d}, capture_output=True, timeout=60)
    t = next(Path(d, "logs").glob("*.log")).read_text(encoding="utf-8", errors="replace")
    crash = "access violation" if sys.platform == "win32" else "Segmentation fault"
    check("a native crash right after a line: the line and the crash are both there",
          "the last words" in t and crash in t and t.index("the last words") < t.index(crash),
          t[-500:])

# freezes, the start and the Live Preview: each says how long and why
import ctypes  # noqa: E402
import time  # noqa: E402

sessionlog.heartbeat()
time.sleep(1.5)                                      # (the watchdog has its first note of who used what)
sessionlog.heartbeat()
if sys.platform == "win32":
    n, t0 = len(said("stall", "detail")), time.perf_counter()
    ctypes.PyDLL("kernel32").Sleep(1500)             # keeps Python's lock: the watchdog can't run either
    sessionlog.heartbeat(time.perf_counter() - t0)
    time.sleep(0.6)
    sessionlog.heartbeat()
    lines = said("stall", "detail")[n:]
    check("a freeze that stops the watchdog too: one detail line, with processor and drive", len(lines) == 1
          and "1.5 s" in lines[0] and "held up" in lines[0] and "computer" in lines[0] and "drive" in lines[0], lines)
    n = len(said("stall", "detail"))
    for _ in range(12):
        time.sleep(0.1)
        sessionlog.heartbeat()
    check("no detail line without a freeze", len(said("stall", "detail")) == n, LOG[-2:])
sessionlog._watchdog().beat = None

from workbench import live_preview, startup  # noqa: E402

pr = startup.Progress(None)
pr.stage("libs")
time.sleep(0.12)
pr.stage("window")
pr._end(time.perf_counter())
pr.say()
check("the start: how long, and each stage", said("start", "ready", "after launch", "libs 0.1 s", "window 0.0 s"), LOG[-1])

eng, n = live_preview.PreviewEngine(), [0]


def compute(want, head, hgen, gen):
    n[0] += 1
    if n[0] == 3:
        raise ValueError("made on purpose")
    return {"image": object(), "rect": None, "note": ""}


eng._compute = compute
with patch.object(sessionlog, "error"):
    for _ in range(3):
        eng.request(slide, live_preview.QRectF(0, 0, 10, 10), {"kind": "deep"}, head={"decoder": b""})
        time.sleep(0.15)
eng.clear()
eng.clear()
check("Live Preview: the first picture, then one line when it closes", said("preview", "first picture") and
      [t for t in said("preview", "closed after") if "drawn 2x" in t and "slowest" in t and "failed 1x" in t]
      and len(said("preview", "closed after")) == 1, said("preview"))
eng.shutdown()

print(f"{sum(res)}/{len(res)} passed", flush=True)
from leave import leave  # noqa: E402
leave(0 if all(res) else 1)
