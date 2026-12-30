"""The session log: what happened in this run of DIVA, so a problem can be traced afterwards from what was actually
done rather than guessed at.

One plain-text file per run in Documents/DIVA/logs ("session 2026-11-23 151200.log"), the newest KEEP kept. Each line:
the time, seconds since the start, a kind in brackets, then what happened ("[click]", "[key]", "[shortcut]",
"[menu]", "[window]", "[slide]", "[annos]", "[edit]", "[tool]", "[job]", "[message]", "[ERROR]", "[qt]", "[stall]",
"[wand]", "[slow]"); lines from worker threads end with the thread's name. When the window stops responding for a second
or more, or watched work (a wand stroke) runs long, a line says where its thread was and who used the processor
meanwhile (the watchdog, below).

What goes in:
- a header: DIVA, Python, Qt and Windows versions, this computer's memory and graphics cards, and whether the last
  session ended normally (its log has no "session ended" line when DIVA crashed or was killed);
- what was done (`Watcher`, an event filter on the whole application): clicks (on a button: its text or tooltip; on a
  list or table: the row's text; on the slide: where, in slide pixels, and the tool), key presses with Ctrl / Alt or
  special keys (Delete, Escape, Enter, F-keys) and which widget had the keyboard focus, keyboard shortcuts that fired
  (and two that clashed), menu items chosen, dialogs and message boxes opened (with their text) and closed;
- what DIVA did, logged where it happens: slides shown and closed (size, pixel size, reader), annotations loaded (the
  size and pixel size they were given), annotation edits (by their undo names), undo / redo, tool changes, AI jobs
  started / finished / failed (settings, time, device), and every message shown to the user;
- every error, in full: Python errors on the interface thread and in worker threads, Qt's warnings, and a native
  crash's stack (faulthandler), so even a hard crash leaves its trace in the file.

Not recorded: typed text (plain keys), slide images or annotation shapes (names and counts only).
`log(kind, text)` from anywhere, any thread. `relay.error` (a Qt signal, queued to the interface thread) fires for each
error so the window can show it."""
import faulthandler
import os
import platform
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

KEEP = 20                      # session logs kept (the oldest are deleted at start)
ENDED = "session ended"        # the last line of a session that ended normally

_lock = threading.RLock()
_file = None
_path = None
_t0 = time.perf_counter()
_in_error = threading.local()

# The file is written by a thread of its own, so a drive that stops answering can't freeze the window. log() still
# waits for its line, but only WAIT_S and only while the writer keeps up: a crash right after it finds it in the file.
WAIT_S = 0.05
_lines = queue.SimpleQueue()
_wrote = threading.Condition()
_count = [0, 0]                # lines given to the writer, lines it has written
relay = None                   # _Relay: .error(str) for the window (made by start())


def folder():
    from .annotations import data_dir
    return data_dir() / "logs"


def path():
    """This session's log file (None before start())."""
    return _path


def started():
    return _file is not None


def _write():
    while True:
        lines = [_lines.get()]
        while not _lines.empty() and len(lines) < 1000:
            lines.append(_lines.get())
        t0 = time.perf_counter()
        try:
            _file.write("".join(lines))
            _file.flush()
        except Exception:
            pass
        secs = time.perf_counter() - t0
        with _wrote:
            _count[1] += len(lines)
            _wrote.notify_all()
        if secs >= 1.0:
            log("drive", f"writing this log took {secs:.1f} s")


def flush(secs=2.0):
    """Wait until the file has every line so far, `secs` at most. True if it has."""
    with _wrote:
        n = _count[0]
        return _wrote.wait_for(lambda: _count[1] >= n, secs)


def start():
    """Open this session's log (once per process) and install the error hooks. Returns its path."""
    global _file, _path, _t0, relay
    with _lock:
        if _file is not None:
            return _path
        d = folder()
        d.mkdir(parents=True, exist_ok=True)
        previous = _previous(d)
        name = time.strftime("session %Y-%m-%d %H%M%S")
        p = d / f"{name}.log"
        k = 2
        while p.exists():
            p = d / f"{name} ({k}).log"
            k += 1
        _file = open(p, "a", encoding="utf-8", buffering=1)
        _path = p
        _t0 = time.perf_counter()
        threading.Thread(target=_write, name="diva-log", daemon=True).start()
        _prune(d, keep=p)
    _install_hooks()
    from PySide6.QtCore import QObject, Signal

    class _Relay(QObject):
        error = Signal(str)
    relay = _Relay()
    _header(previous)
    return _path


def _previous(d):
    """(file name, ended normally) of the newest earlier log, or None."""
    logs = sorted(d.glob("session *.log"), key=lambda q: q.stat().st_mtime)
    if not logs:
        return None
    last = logs[-1]
    try:
        with open(last, "rb") as f:
            f.seek(max(0, last.stat().st_size - 4096))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return (last.name, None)
    return (last.name, ENDED in tail)


def _prune(d, keep):
    logs = sorted(d.glob("session *.log"), key=lambda q: q.stat().st_mtime)
    for q in logs[:-KEEP]:
        if q != keep:
            try:
                q.unlink()
            except OSError:
                pass


def _header(previous):
    from .branding import APP_NAME, APP_VERSION
    try:
        from PySide6 import __version__ as pyside
        from PySide6.QtCore import qVersion
        qt = f"PySide6 {pyside}, Qt {qVersion()}"
    except Exception:
        qt = "Qt ?"
    log("start", f"{APP_NAME} {APP_VERSION}; Python {platform.python_version()}; {qt}; "
                 f"{platform.platform()}; {sys.executable}")
    log("start", f"data folder {folder().parent}; pid {os.getpid()}")
    try:
        from . import resources
        log("start", "this computer: " + resources.summary())
        for i, n, m in resources.gpus():
            log("start", f"graphics card {i}: {n}, {resources.size_text(m)} of its own")
    except Exception as e:
        log("start", f"(couldn't read this computer's resources: {e})")
    if previous is not None:
        name, ok = previous
        log("start", f"previous session ({name}) " + ("ended normally" if ok else
                                                      "did NOT end normally (crashed or was closed by force)"))


def log(kind, text):
    """One line: time, seconds since the start, [kind], text (and the thread, when not the main one)."""
    f = _file
    if f is None:
        return
    now = time.time()
    th = threading.current_thread()
    who = "" if th is threading.main_thread() else f"   <{th.name}>"
    line = (f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int(now * 1000) % 1000:03d} "
            f"{time.perf_counter() - _t0:9.2f}s  [{kind}] {text}{who}\n")
    with _wrote:
        behind = _count[0] > _count[1]
        _count[0] += 1
        n = _count[0]
        _lines.put(line)
        if not behind and th.name != "diva-log":
            _wrote.wait_for(lambda: _count[1] >= n, WAIT_S)


def error(text, exc=None):
    """An error: logged in full (with the traceback when `exc` is (type, value, tb)) and passed to the window."""
    if getattr(_in_error, "on", False):          # an error while reporting an error: just the line
        log("ERROR", text)
        return
    _in_error.on = True
    try:
        tb = "".join(traceback.format_exception(*exc)) if exc else ""
        log("ERROR", text + ("\n" + tb.rstrip() if tb else ""))
        r = relay
        if r is not None:
            try:
                r.error.emit(text)
            except Exception:
                pass
    finally:
        _in_error.on = False


def failure(what, exc):
    """A job that failed: the full error with where it happened, for the log only (the job itself tells the person).
    A job someone stopped isn't a failure. Then what Windows noted lately (system_trouble)."""
    if str(exc) == "Canceled" or type(exc).__name__ in ("Cancelled", "InterruptedError"):
        return
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
    log("FAILED", f"{what}: {type(exc).__name__}: {exc}\n{tb}")
    system_trouble()


# Windows' own events that explain a failed or slow job: (provider, event) -> what happened
_EVENTS = {("Display", 4101): "the graphics driver stopped responding and was restarted",
           ("disk", 7): "the disk has a bad block",
           ("disk", 51): "an error while writing memory to the disk",
           ("disk", 153): "a disk read or write had to be repeated",
           ("Microsoft-Windows-Resource-Exhaustion-Detector", 2004): "Windows ran low on memory"}
_trouble_at = [-1e9]


def system_trouble(minutes=15):
    """Logs what Windows noted in the last minutes (on its own thread, at most once a minute): a graphics driver
    reset, disk errors, no memory left. Nothing is read otherwise, and nothing leaves this computer."""
    if sys.platform != "win32" or time.monotonic() - _trouble_at[0] < 60:
        return
    _trouble_at[0] = time.monotonic()
    threading.Thread(target=_read_events, args=(minutes,), name="windows-events", daemon=True).start()


def _read_events(minutes):
    import re
    import subprocess
    from datetime import datetime, timezone
    names = " or ".join(f"Provider[@Name='{p}']" for p in dict.fromkeys(p for p, _e in _EVENTS))
    query = f"*[System[({names}) and TimeCreated[timediff(@SystemTime) <= {int(minutes * 60000)}]]]"
    try:
        out = subprocess.run(["wevtutil", "qe", "System", "/q:" + query, "/f:xml", "/c:200", "/rd:true"],
                             capture_output=True, text=True, errors="replace", timeout=20,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
        found = {}
        for ev in re.findall(r"<Event .*?</Event>", out, re.S):
            p = re.search(r"Provider Name=['\"]([^'\"]+)", ev)
            e = re.search(r"<EventID[^>]*>(\d+)", ev)
            t = re.search(r"SystemTime=['\"](\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", ev)
            if p and e and t and (p[1], int(e[1])) in _EVENTS:
                found.setdefault((p[1], int(e[1])), []).append(
                    datetime.fromisoformat(t[1]).replace(tzinfo=timezone.utc).astimezone())
        for key, times in found.items():
            log("windows", f"{_EVENTS[key]}, {len(times)}x in the last {minutes:g} min, last at {max(times):%H:%M:%S}")
        if not found:
            log("windows", f"no driver, disk or memory problem noted in the last {minutes:g} min")
    except Exception as e:
        log("windows", f"couldn't read Windows' event log: {type(e).__name__}: {e}")


def end():
    """The last line of a session that ended normally."""
    log("end", ENDED)
    flush()


# ---------------------------------------------------------------- slow work: what the threads were doing
# A watchdog thread samples the stacks of whatever is slow (every SAMPLE_S): the window's thread once it hasn't
# responded for STALL_SAMPLE s, and threads given to watch() (a wand stroke's, after letting go). When it is over,
# the log gets where they were (the innermost lines, by share of the samples) and who used the processor meanwhile
# (each Python thread's processor time, the native threads' together, the whole computer's, page faults): enough to
# tell slow work from a thread kept waiting. Costs nothing while nothing is slow.
SAMPLE_S = 0.1
STALL_SAMPLE = 0.5
STALL_DETAIL = 1.0             # a window stall this long gets its detail line
BASE_S = 1.0                   # how often the watchdog notes who used what, for a stall it could not see begin


def _drive():
    """What the drive DIVA runs from has done so far: (bytes read, idle time, clock) in Windows' own units, or None."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _Perf(ctypes.Structure):                  # DISK_PERFORMANCE
            _fields_ = [(n, ctypes.c_longlong) for n in ("read", "written", "rt", "wt", "idle")] + [
                (n, wintypes.DWORD) for n in ("rc", "wc", "queue", "split")] + [
                ("clock", ctypes.c_longlong), ("number", wintypes.DWORD), ("manager", wintypes.WCHAR * 8)]
        k = ctypes.WinDLL("kernel32")
        k.CreateFileW.restype = wintypes.HANDLE
        h = k.CreateFileW("\\\\.\\" + os.path.splitdrive(sys.executable)[0], 0, 3, None, 3, 0, None)
        if h is None or h == wintypes.HANDLE(-1).value:
            return None
        try:
            p, got = _Perf(), wintypes.DWORD()
            ok = k.DeviceIoControl(wintypes.HANDLE(h), 0x70020, None, 0, ctypes.byref(p), ctypes.sizeof(p),
                                   ctypes.byref(got), None)          # IOCTL_DISK_PERFORMANCE
            return (p.read, p.idle, p.clock) if ok else None
        finally:
            k.CloseHandle(wintypes.HANDLE(h))
    except Exception:
        return None


def since_launch():
    """Seconds since Windows started this process (Python and Qt load before the log can begin), or None."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        a, b, c, d = (ctypes.c_ulonglong() for _ in range(4))
        if k.GetProcessTimes(wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(a), ctypes.byref(b),
                             ctypes.byref(c), ctypes.byref(d)):
            return max(0.0, time.time() - (a.value / 1e7 - 11644473600))
    except Exception:
        pass
    return None


def _snapshot():
    """Processor times now: {"t", "threads": {native id: (name, seconds)}, "proc", "busy", "all", "faults"}
    (Windows; elsewhere only "t" and the thread names)."""
    out = {"t": time.perf_counter(), "threads": {}, "proc": None, "busy": None, "all": None, "faults": None,
           "drive": _drive()}
    ths = {t.native_id: t.name for t in threading.enumerate() if t.native_id is not None}
    if sys.platform == "darwin":
        import resource
        import psutil
        # macOS can reuse its aggregate CPU reading across short strokes.
        # The per-core counters update independently.
        cores = psutil.cpu_times(percpu=True)
        total = sum(map(sum, cores))
        usage = resource.getrusage(resource.RUSAGE_SELF)
        out.update(proc=time.process_time(), busy=total - sum(c.idle for c in cores), all=total,
                   faults=usage.ru_minflt + usage.ru_majflt)
    if os.name != "nt":
        out["threads"] = {n: (name, None) for n, name in ths.items()}
        return out
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.OpenThread.restype = wintypes.HANDLE
        k.GetCurrentProcess.restype = wintypes.HANDLE
        a, b, c, d = (ctypes.c_ulonglong() for _ in range(4))
        for nid, name in ths.items():
            h = k.OpenThread(0x0800, False, nid)            # THREAD_QUERY_LIMITED_INFORMATION
            if not h:
                continue
            if k.GetThreadTimes(wintypes.HANDLE(h), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c), ctypes.byref(d)):
                out["threads"][nid] = (name, (c.value + d.value) / 1e7)
            k.CloseHandle(wintypes.HANDLE(h))
        proc = wintypes.HANDLE(k.GetCurrentProcess())
        if k.GetProcessTimes(proc, ctypes.byref(a), ctypes.byref(b), ctypes.byref(c), ctypes.byref(d)):
            out["proc"] = (c.value + d.value) / 1e7
        if k.GetSystemTimes(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)):   # idle, kernel (with idle), user
            out["all"] = (b.value + c.value) / 1e7
            out["busy"] = out["all"] - a.value / 1e7

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (f"f{i}", ctypes.c_size_t) for i in range(8)]
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if k.K32GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            out["faults"] = pmc.PageFaultCount
    except Exception:
        pass
    return out


def _thread_handle(native):
    """A handle to a thread by its native id (Windows), kept open so its processor time can still be read after
    it ends; None elsewhere or if it can't be opened."""
    if os.name != "nt" or native is None:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.OpenThread.restype = wintypes.HANDLE
        return k.OpenThread(0x0800, False, native) or None     # THREAD_QUERY_LIMITED_INFORMATION
    except Exception:
        return None


def _thread_secs(h):
    """A thread's processor time (kernel + user) in seconds from its handle, or None."""
    if h is None:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        a, b, c, d = (ctypes.c_ulonglong() for _ in range(4))
        if ctypes.windll.kernel32.GetThreadTimes(wintypes.HANDLE(h), ctypes.byref(a), ctypes.byref(b),
                                                 ctypes.byref(c), ctypes.byref(d)):
            return (c.value + d.value) / 1e7
    except Exception:
        pass
    return None


def _close_handle(h):
    if h is not None:
        try:
            import ctypes
            from ctypes import wintypes
            ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(h))
        except Exception:
            pass


def _usage(a, b, me=None, me_secs=None):
    """Who used the processor between two snapshots, as text. `me_secs`: the watched thread's processor time,
    from its own handle (used when it has ended before the second snapshot)."""
    wall = max(1e-6, b["t"] - a["t"])
    parts, py = [], 0.0
    rows = []
    for nid, (name, t1) in b["threads"].items():
        t0 = a["threads"].get(nid, (name, None))[1]
        if t1 is None or t0 is None:
            continue
        dt = max(0.0, t1 - t0)
        py += dt
        if nid == me:
            parts.append(f"this thread {dt:.1f} s of processor in {wall:.1f} s")
        elif dt >= 0.05:
            rows.append((dt, name))
    if me is not None and me_secs is not None and not any(p.startswith("this thread") for p in parts):
        py += me_secs                                   # it ended before the second snapshot: from its handle
        parts.append(f"this thread {me_secs:.1f} s of processor in {wall:.1f} s")
    rows.sort(reverse=True)
    if rows:
        parts.append("other threads: " + ", ".join(f"{n} {dt:.1f} s" for dt, n in rows[:5]))
    if a["proc"] is not None and b["proc"] is not None:
        native = (b["proc"] - a["proc"]) - py
        if native >= 0.05:
            parts.append(f"native threads (Qt, Numba, decoders) {native:.1f} s")
    if a["all"] is not None and b["all"] is not None and b["all"] > a["all"]:
        parts.append(f"computer {100 * (b['busy'] - a['busy']) / (b['all'] - a['all']):.0f} % busy")
    if a["faults"] is not None and b["faults"] is not None:
        parts.append(f"{(b['faults'] - a['faults']) / wall:,.0f} page faults/s")
    if a.get("drive") and b.get("drive") and b["drive"][2] > a["drive"][2]:
        (r0, i0, c0), (r1, i1, c1) = a["drive"], b["drive"]
        parts.append(f"drive {100 * min(1.0, max(0.0, 1 - (i1 - i0) / (c1 - c0))):.0f} % busy, "
                     f"{(r1 - r0) / 1e6:,.0f} MB read")
    return "; ".join(parts)


def _stack_at(frame, depth=3):
    """A stack's innermost lines: 'file:line function < file:line function < ...'."""
    parts = []
    while frame is not None and len(parts) < depth:
        co = frame.f_code
        parts.append(f"{os.path.basename(co.co_filename)}:{frame.f_lineno} {co.co_name}")
        frame = frame.f_back
    return " < ".join(parts)


class _Watchdog:
    def __init__(self):
        self.lock = threading.Lock()
        self.beat = None                       # the window's thread's last tick (None: not ticking, not watched)
        self.watches = {}
        self.stall = None                      # the window's stall being sampled
        self.over = None                       # (start, seconds) of a stall that just ended, from the window's thread
        self.base = None                       # who had used what, up to BASE_S before a stall
        self.count = 0
        threading.Thread(target=self._run, name="diva-watchdog", daemon=True).start()

    def watch(self, name, thread, limit):
        h = _thread_handle(thread.native_id)
        w = {"name": name, "ident": thread.ident, "native": thread.native_id, "limit": limit,
             "t0": time.perf_counter(), "snap": _snapshot(), "samples": {}, "n": 0, "held": 0.0,
             "handle": h, "cpu0": _thread_secs(h)}
        with self.lock:
            self.count += 1
            self.watches[self.count] = w
            return self.count

    def done(self, token, thread_secs=None):
        with self.lock:
            w = self.watches.pop(token, None)
        if w is None:
            return None
        w["thread_secs"] = thread_secs
        secs = time.perf_counter() - w["t0"]
        try:
            return None if secs < w["limit"] else self._summary(w, secs)
        finally:
            _close_handle(w.get("handle"))

    def _summary(self, w, secs):
        top = sorted(w["samples"].items(), key=lambda kv: -kv[1])[:3]
        where = "; ".join(f"{100 * n / max(1, w['n']):.0f} % {s}" for s, n in top) or "no samples"
        held = f"; the watchdog itself held up {w['held']:.1f} s (native code holding Python's lock)" \
            if w["held"] >= 0.2 else ""
        c0, c1 = w.get("cpu0"), _thread_secs(w.get("handle"))
        me_secs = max(0.0, c1 - c0) if c0 is not None and c1 is not None else w.get("thread_secs")
        return (f"{w['name']}: {secs:.1f} s; where ({w['n']} samples): {where}; "
                f"{_usage(w['snap'], _snapshot(), w['native'], me_secs)}{held}")

    def _sample(self, w, frames):
        f = frames.get(w["ident"])
        if f is not None:
            s = _stack_at(f)
            w["samples"][s] = w["samples"].get(s, 0) + 1
            w["n"] += 1

    def _run(self):
        main = threading.main_thread()
        last = time.perf_counter()
        while True:
            time.sleep(SAMPLE_S)
            try:
                now = time.perf_counter()
                held, last = now - last - SAMPLE_S, now
                with self.lock:
                    ws = list(self.watches.values())
                beat = self.beat
                over, self.over = self.over, None
                if over is not None and self.stall is None and STALL_DETAIL <= over[1] < 120:
                    # it was over before this thread got to run: no samples, but who used what is still known
                    log("stall", "detail: " + self._summary(
                        {"name": "the window's thread", "native": main.native_id, "samples": {}, "n": 0,
                         "snap": self.base or _snapshot(), "held": max(0.0, held)}, over[1]))
                late = beat is not None and now - beat > STALL_SAMPLE
                if late and self.stall is None:
                    self.stall = {"name": "the window's thread", "ident": main.ident, "native": main.native_id,
                                  "limit": 0, "t0": beat, "samples": {}, "n": 0, "held": 0.0,
                                  # (held up itself: what was used meanwhile counts from before)
                                  "snap": self.base if held > STALL_SAMPLE and self.base else _snapshot()}
                if self.stall is not None and not late:
                    st, self.stall = self.stall, None
                    secs = (beat or now) - st["t0"]
                    if STALL_DETAIL <= secs < 120:          # (longer: the computer was asleep)
                        log("stall", "detail: " + self._summary(st, secs))
                if self.stall is None and beat is not None and (
                        self.base is None or now - self.base["t"] > BASE_S):
                    self.base = _snapshot()
                if not ws and self.stall is None:
                    continue
                frames = sys._current_frames()
                for w in ws + ([self.stall] if self.stall is not None else []):
                    self._sample(w, frames)
                    if held > 0.2:
                        w["held"] += held
                del frames
            except Exception:
                pass


_dog = None


def _watchdog():
    global _dog
    if _dog is None:
        with _lock:
            if _dog is None:
                _dog = _Watchdog()
    return _dog


def heartbeat(late=0.0):
    """The window's thread is responding (Watcher's stall timer, every 0.1 s), after not doing so for `late` s."""
    dog, now = _watchdog(), time.perf_counter()
    if late >= STALL_DETAIL:
        dog.over = (now - late, late)
    dog.beat = now


def watch(name, thread, limit):
    """Sample `thread`'s stack from now until watch_done(token); returns the token."""
    return _watchdog().watch(name, thread, limit)


def watch_done(token, thread_secs=None):
    """Stop watching: the detail text (where it was, who used the processor) if it ran `limit` s or more, else
    None."""
    return _watchdog().done(token, thread_secs)


# ---------------------------------------------------------------- hooks
_hooks = False


def _install_hooks():
    global _hooks
    if _hooks:
        return
    _hooks = True
    try:
        faulthandler.enable(file=_file, all_threads=True)     # a native crash's stacks, into this file
    except Exception:
        pass
    before = sys.excepthook

    def excepthook(t, v, tb):
        error(f"{t.__name__}: {v}", (t, v, tb))
        try:
            before(t, v, tb)
        except Exception:
            pass
    sys.excepthook = excepthook
    before_th = threading.excepthook

    def thread_hook(a):
        error(f"in thread {a.thread.name if a.thread else '?'}: {a.exc_type.__name__}: {a.exc_value}",
              (a.exc_type, a.exc_value, a.exc_traceback))
        try:
            before_th(a)
        except Exception:
            pass
    threading.excepthook = thread_hook
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
        levels = {QtMsgType.QtWarningMsg: "warning", QtMsgType.QtCriticalMsg: "critical",
                  QtMsgType.QtFatalMsg: "fatal"}

        def qt_handler(mode, ctx, message):
            lv = levels.get(mode)
            if lv is None:
                return
            where = f" ({ctx.file}:{ctx.line})" if ctx is not None and ctx.file else ""
            log("qt", f"{lv}: {message}{where}")
            if mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
                error(f"Qt {lv}: {message}")
            try:
                sys.stderr.write(f"{lv}: {message}\n")
            except Exception:
                pass
        qInstallMessageHandler(qt_handler)
    except Exception:
        pass


# ---------------------------------------------------------------- what was done (an application event filter)
def describe(w, pos=None):
    """A short, human description of a widget (and, for item views, the row under `pos`)."""
    from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QComboBox, QLineEdit, QMenu, QTabBar,
                                   QAbstractSpinBox, QSlider)
    if w is None:
        return "nothing"
    view = w.parentWidget() if w.parentWidget() is not None else None
    if isinstance(view, QAbstractItemView) and w is view.viewport():
        if pos is not None:
            idx = view.indexAt(pos)
            if idx.isValid():
                txt = str(idx.data() or "").replace("\n", " ")[:80]
                return f"{_name(view)} row {idx.row()} '{txt}'"
        return f"{_name(view)} (empty area)"
    if hasattr(view, "_tool") and w is getattr(view, "viewport", lambda: None)():
        return "the slide"
    if isinstance(w, QTabBar) and pos is not None:
        i = w.tabAt(pos)
        if i < 0:
            return "tab bar"
        tip = w.tabToolTip(i).splitlines()[0] if w.tabToolTip(i) else ""
        return f"tab '{w.tabText(i) or tip}'"
    if isinstance(w, QAbstractButton):
        t = w.text().replace("&", "") or (w.toolTip().splitlines()[0] if w.toolTip() else "") or w.objectName()
        state = (" (now on)" if not w.isChecked() else " (now off)") if w.isCheckable() else ""
        return f"button '{t}'{state}{_where(w)}"
    if isinstance(w, QComboBox):
        return f"dropdown showing '{w.currentText()}'{_where(w)}"
    if isinstance(w, (QLineEdit, QAbstractSpinBox, QSlider)):
        tip = w.toolTip().splitlines()[0] if w.toolTip() else ""
        return f"{type(w).__name__} {tip or w.objectName() or ''}{_where(w)}".rstrip()
    if isinstance(w, QMenu):
        return f"menu '{w.title()}'" if w.title() else "menu"
    return f"{_name(w)}{_where(w)}"


def _name(w):
    n = w.objectName()
    return f"{type(w).__name__}" + (f" '{n}'" if n and not n.startswith("qt_") else "")


def _where(w):
    """The nearest named place around a widget: a titled section, a tab page, or the window."""
    p = w.parentWidget()
    hops = 0
    while p is not None and hops < 12:
        title = getattr(p, "title_text", None) or (p.windowTitle() if p.isWindow() else "")
        if callable(title):
            title = title()
        if title:
            return f" in '{title}'"
        p = p.parentWidget()
        hops += 1
    return ""


class Watcher:
    """Logs what the user does, from an event filter on the whole application (see the module doc). Made after
    the QApplication; never raises."""

    def __init__(self, app):
        from PySide6.QtCore import QEvent, QObject

        watcher = self

        class _Filter(QObject):
            def eventFilter(self, obj, ev):
                try:
                    watcher._event(obj, ev)
                except Exception:
                    pass
                return False
        self.E = QEvent
        self._seen = None
        self._held = None           # a button pressed and not let go yet: (button, its name, where, when)
        self.filter = _Filter(app)
        app.installEventFilter(self.filter)
        from PySide6.QtCore import Qt
        self.Qt = Qt
        self.KEYS = {Qt.Key_Delete, Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Backspace, Qt.Key_Tab} | {
            getattr(Qt, f"Key_F{i}") for i in range(1, 13)}
        # the window stalling: a timer ticking every 0.1 s on the window's thread; a tick late by more than
        # 0.2 s means the window couldn't respond that long (logged when it can again)
        import time
        from PySide6.QtCore import QTimer
        self._tick = time.perf_counter()
        self.stall_timer = QTimer(self.filter, interval=100, timeout=self._stall_check)
        self.stall_timer.start()
        heartbeat()                              # watched from here on: building the window counts too

    def _stall_check(self):
        import time
        now = time.perf_counter()
        late, self._tick = now - self._tick - 0.1, now
        heartbeat(late)                          # (the watchdog samples the window's stack while it is late)
        if 0.2 < late < 120:                     # (longer: the computer was asleep)
            try:
                log("stall", f"the window didn't respond for {late:.2f} s")
            except Exception:
                pass

    def _once(self, ev, *key):
        """True the first time an event is seen (it travels up through parents; each sees it)."""
        k = (int(ev.type()), getattr(ev, "timestamp", lambda: 0)()) + key
        if k == self._seen:
            return False
        self._seen = k
        return True

    def _button_press(self, obj, ev, pos):
        """A press on a button is half a click: remember it, to log how it was let go (_button_release)."""
        import time
        from PySide6.QtWidgets import QAbstractButton
        if self._held is not None:                       # the last press never got its release
            log("release", f"{self._held[1]}: not seen (another press came first)")
            self._held = None
        if isinstance(obj, QAbstractButton) and ev.button() == self.Qt.LeftButton:
            t = obj.text().replace("&", "") or (obj.toolTip().splitlines()[0] if obj.toolTip() else "")
            self._held = (obj, f"button '{t or obj.objectName()}'", pos, time.monotonic(), obj.isEnabled())

    def _button_release(self, obj, ev):
        """How a press on a button ended: after how long, where the pointer was, and so whether it counted
        (Qt ignores a release off the button; the press alone says nothing of that)."""
        import time
        if self._held is None or obj is not self._held[0] or ev.button() != self.Qt.LeftButton:
            return
        (b, name, start, t0, enabled), self._held = self._held, None
        p = ev.position().toPoint()
        r = b.rect()
        off = max(r.left() - p.x(), p.x() - r.right(), r.top() - p.y(), p.y() - r.bottom(), 0)
        if not enabled:
            did = "nothing: the button is grayed out"
        elif getattr(b, "on_press", False):
            did = "acted on the press"
        else:
            did = "counted" if b.hitButton(p) else "NOT counted: let go off the button"
        log("release", f"{name}: after {time.monotonic() - t0:.2f} s, pointer moved "
                       f"{(p - start).manhattanLength()} px, " + (f"{off} px off it" if off else "on it") + f", {did}")

    def _event(self, obj, ev):
        E, t = self.E, ev.type()
        if t == E.MouseButtonPress:
            from PySide6.QtWidgets import QWidget
            if not isinstance(obj, QWidget) or not self._once(ev, int(ev.button().value)):
                return
            pos = ev.position().toPoint()
            self._button_press(obj, ev, pos)
            mods = _mods(ev.modifiers())
            btn = {self.Qt.LeftButton: "", self.Qt.RightButton: "right-", self.Qt.MiddleButton: "middle-"}.get(
                ev.button(), "other-")
            view = obj.parentWidget()
            if hasattr(view, "_tool") and obj is view.viewport():
                sp = view.mapToScene(pos)
                log("click", f"{mods}{btn}click on the slide at ({sp.x():,.0f}, {sp.y():,.0f}) px, tool "
                             f"{view._tool}, zoom {view.transform().m11():.3g} screen px per slide px")
            else:
                log("click", f"{mods}{btn}click on {describe(obj, pos)}")
        elif t == E.MouseButtonDblClick:
            from PySide6.QtWidgets import QWidget
            if isinstance(obj, QWidget) and self._once(ev):
                log("click", f"double-click on {describe(obj, ev.position().toPoint())}")
        elif t == E.MouseButtonRelease:
            from PySide6.QtWidgets import QMenu
            self._button_release(obj, ev)
            if isinstance(obj, QMenu) and self._once(ev):
                a = obj.actionAt(ev.position().toPoint())
                if a is not None and a.isEnabled() and not a.menu() and not a.isSeparator():
                    log("menu", f"'{a.text().replace('&', '').split(chr(9))[0]}'"
                                + (f" in '{obj.title().replace('&', '')}'" if obj.title() else ""))
        elif t == E.KeyPress:
            from PySide6.QtWidgets import QMenu, QApplication
            k = ev.key()
            if ev.isAutoRepeat() or not self._once(ev, int(k)):
                return
            if isinstance(obj, QMenu) and k in (self.Qt.Key_Return, self.Qt.Key_Enter):
                a = obj.activeAction()
                if a is not None:
                    log("menu", f"'{a.text().replace('&', '').split(chr(9))[0]}' (Enter)")
                return
            mods = ev.modifiers() & (self.Qt.ControlModifier | self.Qt.AltModifier | self.Qt.MetaModifier)
            if not mods and k not in self.KEYS:
                return                                   # typed text: not recorded
            if k in (self.Qt.Key_Control, self.Qt.Key_Shift, self.Qt.Key_Alt, self.Qt.Key_Meta):
                return
            log("key", f"{_keytext(ev)} (no shortcut took it), keyboard focus on "
                       f"{describe(QApplication.focusWidget())}")
        elif t == E.Shortcut:
            if not self._once(ev, str(ev.key().toString())):
                return
            from PySide6.QtWidgets import QApplication
            target = obj
            what = getattr(target, "text", None)
            label = what().replace("&", "") if callable(what) else ""
            par = target.parent() if hasattr(target, "parent") else None
            on = f"'{label}'" if label else f"on {describe(par) if par is not None else '?'}"
            amb = "  CLASHED with another shortcut: neither ran" if ev.isAmbiguous() else ""
            log("shortcut", f"{ev.key().toString()} {on}; keyboard focus on "
                            f"{describe(QApplication.focusWidget())}{amb}")
        elif t == E.Show:
            from PySide6.QtWidgets import QDialog, QMessageBox
            if isinstance(obj, QDialog):
                extra = ""
                if isinstance(obj, QMessageBox):
                    extra = ": " + " ".join((obj.text() + " " + obj.informativeText()).split())[:300]
                elif getattr(obj, "message_text", None):           # DIVA's own (chrome.MessageDialog)
                    extra = ": " + " ".join(str(obj.message_text).split())[:300]
                log("window", f"opened '{obj.windowTitle()}'{extra}")
        elif t == E.Hide:
            from PySide6.QtWidgets import QDialog
            if isinstance(obj, QDialog) and obj.isWindow():
                log("window", f"closed '{obj.windowTitle()}'")


def _mods(m):
    from PySide6.QtCore import Qt
    out = ""
    for flag, name in ((Qt.ControlModifier, "Ctrl+"), (Qt.ShiftModifier, "Shift+"), (Qt.AltModifier, "Alt+")):
        if m & flag:
            out += name
    return out


def _keytext(ev):
    from PySide6.QtGui import QKeySequence
    try:
        s = QKeySequence(ev.keyCombination()).toString()
    except Exception:
        s = ""
    from PySide6.QtCore import Qt
    pad = " (number pad)" if ev.modifiers() & Qt.KeypadModifier else ""
    return (s or f"key {int(ev.key())}") + pad
