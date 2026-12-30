"""What this computer has right now (memory, graphics card), and the limits DIVA's AI jobs set themselves from it.

Read when a job starts, not once: free memory changes with whatever else is open. A job keeps what it collects
under `budget()` (a share of the memory free at that moment), so it never pushes the computer into swapping."""
import contextlib
import ctypes
import os
import sys
import threading as _threading
import time

GB = 1024 ** 3
SHARE = 1 / 3            # a job keeps what it collects under this share of the memory free when it starts
FLOOR = 256 * 1024 ** 2  # ... but may always use this much


def memory():
    """(total, free) bytes of RAM, right now."""
    if sys.platform == "darwin":
        try:
            import psutil
            ram = psutil.virtual_memory()
            return ram.total, ram.available
        except (ImportError, OSError):
            pass
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 * GB, 4 * GB                      # unknown: a modest guess


def budget(share=SHARE):
    """Bytes a job may keep in memory, from what is free right now."""
    return max(FLOOR, int(memory()[1] * share))


_gpus = None


def gpus():
    """[(DirectML device id, name, dedicated memory bytes)] of the hardware graphics adapters (DXGI's order, which
    DirectML's device ids follow). Read once (they don't change while DIVA runs)."""
    global _gpus
    if _gpus is None:
        _gpus = []
        if sys.platform == "win32":
            try:
                from .startup import _dxgi_adapters
                _gpus = [(i, name, mem) for i, (name, flags, _out, mem) in enumerate(_dxgi_adapters())
                         if not flags & 2]
            except Exception:
                _gpus = []
    return _gpus


def ai_gpu():
    """(device id, name, memory) of the adapter AI work runs on: the one with the most memory of its own (on a laptop
    with two, the separate graphics card, not the processor's: 3 times faster on the development laptop,
    and it leaves the computer's own memory alone). None without one."""
    g = gpus()
    return max(g, key=lambda a: a[2]) if g else None


def dml_options():
    """DirectML provider options for an ONNX Runtime session on ai_gpu(). Call it on the thread that makes the
    session: the first time, it wakes the card."""
    a = ai_gpu()
    i = a[0] if a else 0
    _wake(i)
    return {"device_id": i}


_awake, _awake_lock = {}, _threading.Lock()


def _wake(i):
    """Start the graphics driver for card `i` (once). ONNX Runtime would do it while making the first session, holding
    Python's lock, so the whole window stood still for it (up to seconds); called through ctypes it doesn't. The
    Direct3D 12 device is kept: Windows hands the same one to ONNX Runtime."""
    if sys.platform != "win32":
        return
    with _awake_lock:
        if i in _awake:
            return
        _awake[i] = None
        t0 = time.perf_counter()
        try:
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

            def method(obj, index, *argtypes):
                vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
                return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

            factory1 = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
            device = GUID(0x189819F1, 0x1DB6, 0x4B57, (ctypes.c_ubyte * 8)(0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7))
            f, card, dev = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
            if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(factory1), ctypes.byref(f)) < 0:
                return
            try:
                if method(f, 12, wintypes.UINT, ctypes.c_void_p)(f, i, ctypes.byref(card)) < 0:     # EnumAdapters1
                    return
                try:
                    if ctypes.WinDLL("d3d12").D3D12CreateDevice(card, 0xB000, ctypes.byref(device),
                                                                ctypes.byref(dev)) >= 0:            # feature level 11_0
                        _awake[i] = dev
                finally:
                    method(card, 2)(card)                                                          # Release
            finally:
                method(f, 2)(f)
        except Exception:
            pass                                          # (ONNX Runtime then does it itself, or says why it can't)
        from . import sessionlog
        sessionlog.log("gpu", f"graphics card {i} " + ("ready" if _awake[i] else "not started") +
                       f" in {time.perf_counter() - t0:.1f} s")


def cpu_threads():
    """Threads for AI work on the processor: all but one core, so the window stays responsive."""
    return max(1, (os.cpu_count() or 2) - 1)


def size_text(n):
    return f"{n / GB:.1f} GB" if n >= GB else f"{n / 1024 ** 2:.0f} MB"


def summary():
    """One line about this computer, e.g. "16 GB memory (9.2 GB free) · NVIDIA GeForce RTX 3060, 12 GB"."""
    total, free = memory()
    parts = [f"{round(total / GB)} GB memory ({size_text(free)} free)"]
    a = ai_gpu()
    if a:
        _i, name, mem = a
        parts.append(f"{name}, {size_text(mem)}" if mem >= 256 * 1024 ** 2 else f"{name} (shares the memory)")
    else:
        parts.append("CPU inference" if sys.platform == "darwin" else "no graphics card found for AI (the processor does it)")
    return ", ".join(parts)


# ONNX Runtime's DirectML backend must not run models from two threads at once (it crashed DIVA, 2026-11-23: the
# Live Preview's decoder while training ran the encoder): every model run in DIVA goes through gpu_run.
GPU_LOCK = _threading.RLock()


_ort_said = []


def onnxruntime():
    """ONNX Runtime, its telemetry off (Microsoft's Windows builds have it on): DIVA reports nothing about its use."""
    import onnxruntime as ort
    ort.disable_telemetry_events()
    if not _ort_said:
        from . import sessionlog
        _ort_said.append(True)
        sessionlog.log("gpu", f"ONNX Runtime {ort.__version__}, can use: {', '.join(ort.get_available_providers())}")
    return ort


def gpu_failed(what, exc):
    """A model couldn't start on the graphics card and runs on the processor instead: why, for the log."""
    from . import sessionlog
    sessionlog.log("gpu", f"{what} couldn't start on the graphics card, using the processor (slower): "
                          f"{type(exc).__name__}: {str(exc).strip()[:600]}")
    sessionlog.system_trouble()


def gpu_run(session, feeds):
    """session.run(None, feeds), one at a time across DIVA's threads."""
    with timed("waiting for the graphics card"):
        GPU_LOCK.acquire()
    try:
        with timed("running the model"):
            return session.run(None, feeds)
    finally:
        GPU_LOCK.release()


# ---- where a run's time goes (its log line)
_steps = _threading.local()
LEFT_S = 2.0                  # more time than this in no step: the log line says where the thread was meanwhile
_runs, _runs_lock, _sampler = [], _threading.Lock(), [None]


class _Run:
    """One thread's run being timed: its steps, and where it was outside them."""

    def __init__(self):
        self.thread, self.done, self.inside, self.at = _threading.current_thread(), {}, False, {}


def _sample():
    """Every 0.1 s, where each timed thread is while it is in no step. Ends when nothing is being timed."""
    from . import sessionlog
    last = time.perf_counter()
    while True:
        time.sleep(0.1)
        now = time.perf_counter()
        dt, last = now - last, now
        with _runs_lock:
            _runs[:] = [r for r in _runs if r.thread.is_alive()]
            if not _runs:
                _sampler[0] = None
                return
            out = [r for r in _runs if not r.inside]
        if out:
            frames = sys._current_frames()
            for r in out:
                f = frames.get(r.thread.ident)
                if f is not None:
                    where = sessionlog._stack_at(f, 4)
                    r.at[where] = r.at.get(where, 0.0) + dt
            del frames


def steps_begin():
    """Start timing this thread's steps (timed) from zero."""
    steps_end()
    r = _steps.run = _Run()
    with _runs_lock:
        _runs.append(r)
        if _sampler[0] is None:
            _sampler[0] = _threading.Thread(target=_sample, name="diva-steps", daemon=True)
            _sampler[0].start()


@contextlib.contextmanager
def timed(name):
    """Counts the time inside as step `name` of this thread's run. A step within another counts as the outer one's;
    nothing is counted on a thread that isn't timing a run."""
    r = getattr(_steps, "run", None)
    if r is None or r.inside:
        yield
        return
    done, r.inside, t0 = r.done, True, time.perf_counter()
    try:
        yield
    finally:
        r.inside = False
        n, secs = done.get(name, (0, 0.0))
        done[name] = (n + 1, secs + time.perf_counter() - t0)


def steps_end():
    """{step: (times, seconds)} since steps_begin; timing stops."""
    r, _steps.run = getattr(_steps, "run", None), None
    if r is None:
        return {}
    with _runs_lock:
        if r in _runs:
            _runs.remove(r)
    top = sorted(r.at.items(), key=lambda kv: -kv[1])[:3]
    _steps.left = "; ".join(f"{secs:.1f} s {where}" for where, secs in top if secs >= 0.2)
    return r.done


def steps_left():
    """Where this thread was outside any step in the run that just ended, as text."""
    return getattr(_steps, "left", "")


def steps_sum(a, b):
    """Two runs' steps as one (a run in the helper program and DIVA's own part of it)."""
    return {k: tuple(x + y for x, y in zip(a.get(k, (0, 0.0)), b.get(k, (0, 0.0)))) for k in {**a, **b}}


def steps_text(done, total):
    """One line for the log: each step's seconds, how often it happened, and what no step accounts for."""
    parts = []
    for name, (n, secs) in done.items():
        duration = f"{secs:.1f} s" if secs >= 0.05 else f"{secs * 1000:.1f} ms"
        parts.append(f"{name} {duration}" + (f" ({n:,}x)" if n > 1 else ""))
    other = max(0.0, total - sum(secs for _n, secs in done.values()))
    where = f" (at: {steps_left()})" if other >= LEFT_S and steps_left() else ""
    return ", ".join(parts + [f"other {other:.1f} s{where}"])
