"""The program area models run in (area_run_worker), kept open between runs: starting it takes several seconds, most of a
small run. A native crash in the graphics driver ends that program, not DIVA. It closes itself after IDLE_S without a
run, when DIVA quits, and when a training starts (which wants the graphics card's memory)."""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import sessionlog

IDLE_S = 300                  # the helper closes after this long without a run
_lock = threading.Lock()      # one run at a time
_open = [None]                # the helper kept open, or None


class Crashed(RuntimeError):
    """The helper ended by a native crash (the graphics driver, usually)."""


class _Helper:
    def __init__(self, cpu):
        self.cpu, self.t0 = cpu, time.perf_counter()
        env = dict(os.environ)
        if cpu:
            env["DIVA_AREA_CPU"] = "1"
        self.errors = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "workbench.area_run_worker", str(IDLE_S)], cwd=Path(__file__).resolve().parents[1],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.said = queue.Queue()
        threading.Thread(target=self._read, name="area-helper", daemon=True).start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                try:
                    self.said.put(json.loads(line))
                except ValueError:
                    continue
        except (OSError, ValueError):
            pass
        self.said.put(None)                               # it ended

    def alive(self):
        return self.proc.poll() is None

    def ask(self, job):
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass                                          # (it ended: _read says so)

    def end(self):
        if self.alive():
            self.proc.kill()
        code = self.proc.wait()
        for f in (self.proc.stdin,):
            try:
                f.close()
            except OSError:
                pass
        return code

    def detail(self):
        try:
            self.errors.seek(0)
            return self.errors.read().strip()[-3000:]
        except (OSError, ValueError):
            return ""


def close():
    """Close the helper, if one is open (a run in it stops)."""
    h, _open[0] = _open[0], None
    if h is not None:
        h.end()


def run(job, cancel, on_message, cpu=False):
    """Run `job` ({"folder", "slide", "region", "id"}) and pass on what the helper says. Returns the seconds it took
    to start the helper, 0 when it was open already. Raises Crashed, or RuntimeError with what went wrong."""
    with _lock:
        while True:
            h, fresh = _open[0], False
            if h is None or not h.alive() or h.cpu != cpu:
                close()
                h, fresh = _Helper(cpu), True
                _open[0] = h
            h.ask(job)
            started, heard = 0.0, False
            while True:
                if cancel.is_set():
                    close()
                    raise RuntimeError("Canceled")
                try:
                    m = h.said.get(timeout=0.1)
                except queue.Empty:
                    continue
                if m is None:
                    break
                if "ready" in m:
                    started = time.perf_counter() - h.t0 if fresh else 0.0
                    continue
                heard = True
                if "log" in m:
                    sessionlog.log(*m["log"])
                    if "using the processor" in m["log"][1]:
                        sessionlog.system_trouble()
                elif "error" in m:
                    close()
                    sessionlog.log("job", "the area models' helper failed:\n" + m.get("trace", m["error"]))
                    raise RuntimeError(m["error"])
                else:
                    on_message(m)
                    if m.get("done"):
                        if cpu and not os.environ.get("DIVA_AREA_CPU"):
                            close()                       # (the next run tries the graphics card again)
                        return started
            code = h.end()                                # it ended before it was done
            _open[0] = None
            if not fresh and not heard and code == 0:
                continue                                  # it had just closed itself: a new one
            detail = h.detail()
            sessionlog.log("job", f"Area inference worker exited ({code}): {detail}")
            sessionlog.system_trouble()
            if code & 0x80000000:
                raise Crashed(f"Area inference worker stopped (code {code})")
            raise RuntimeError(f"Area inference worker stopped (code {code})"
                               + (f": {detail.splitlines()[-1]}" if detail else ""))
