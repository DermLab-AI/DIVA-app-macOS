"""Run DIVA's check suites and print a short summary.

    .venv\\Scripts\\python tests\\run.py undo undo_app        some suites (names from tests/README.md)
    .venv\\Scripts\\python tests\\run.py annotations          a group
    .venv\\Scripts\\python tests\\run.py all                  everything (about 35 minutes)

Each suite runs in its own process with a temporary data folder, so nothing touches Documents/DIVA."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUPS = {
    "annotations": ["store", "undo", "anno", "undo_app", "select", "lasso", "merge", "wand", "ruler", "shapes"],
    "viewer": ["gpu", "annogpu", "fps", "gcthread", "smooth", "real", "flicker", "gap", "mouse", "motion", "round3", "round4", "round6", "screenshot", "display", "link"],
    "readers": ["ome", "direct", "half", "mag", "ndpi"],
    "panels": ["splash", "db", "search", "sort", "library", "slideid", "round5", "empty", "train", "joblog", "opening", "phenotype", "phenotype_ui", "training_tools", "livepreview", "nuclei", "detector", "hud", "minpiece", "review", "annoman", "sessionlog", "align", "jobs", "restart", "quantify", "spatial", "exports", "deadends", "trash", "undo", "pan", "assistant", "panel", "rename", "theme", "ui", "demo"],
    "cells": ["cells"],
    "explore": ["pca", "explore"],
}
GROUPS["all"] = [n for g in ("annotations", "viewer", "readers", "panels", "cells", "explore") for n in GROUPS[g]]


def run(name, out):
    script = HERE / f"{name}_check.py"
    if not script.exists():
        return name, None, f"no such suite: {script.name}", 0.0
    # each suite gets its own empty data folder (annotations and the slide library), never Documents/DIVA;
    # suites that set DIVA_DATA themselves keep theirs
    env = dict(os.environ, PYTHONIOENCODING="utf-8", DIVA_DATA=tempfile.mkdtemp(prefix=f"diva_{name}_"))
    env.setdefault("NUMBA_CACHE_DIR", str(out / "numba-cache"))
    t0 = time.perf_counter()
    runner = [str(HERE / "_macos.py")] if sys.platform == "darwin" else []
    p = subprocess.run([sys.executable, *runner, str(script), str(ROOT), str(out)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, cwd=str(ROOT), timeout=900)
    secs = time.perf_counter() - t0
    lines = (p.stdout + p.stderr).splitlines()
    passed = sum(l.startswith("PASS") for l in lines)
    failed = [l for l in lines if l.startswith("FAIL")]
    skipped = [l for l in lines if l.startswith("SKIP")]          # a check that couldn't be made (listed, not failed)
    crashed = p.returncode != 0 or any("Traceback" in l for l in lines)
    detail = failed + skipped + ([l for l in lines[-8:]] if crashed else [])
    return name, (passed, len(failed), crashed), detail, secs


def screen_on():
    """Wake the screen and keep it on while the suites run: frame timings are wrong while it is off (Windows
    holds every frame back). A zero-pixel mouse move counts as the user's input; the display request ends when
    this process does, and the power settings are left alone. Returns a warning, or None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
    u32.mouse_event(0x0001, 0, 0, 0, 0)                          # MOUSEEVENTF_MOVE by 0: the pointer stays put
    k32.SetThreadExecutionState(0x80000000 | 0x00000002 | 0x00000001)   # continuous: display + system required

    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]
    li = LastInput(ctypes.sizeof(LastInput), 0)
    time.sleep(0.5)                                              # let the display come back before the first suite
    u32.GetLastInputInfo(ctypes.byref(li))
    if (k32.GetTickCount() - li.dwTime) & 0xFFFFFFFF > 2000:
        return "the screen could not be woken: frame timings may fail"
    desk = u32.OpenInputDesktop(0, False, 0x0100)                # none while Windows is locked
    if not desk:
        return "Windows is locked: frame timings may fail"
    u32.CloseDesktop(desk)
    return None


def main(args):
    sys.stdout.reconfigure(line_buffering=True)         # each suite's result as it comes, also into a file
    warning = screen_on()
    if warning:
        print("NOTE  " + warning)
    names = []
    for a in args or ["all"]:
        names += GROUPS.get(a, [a])
    out = Path(tempfile.mkdtemp(prefix="diva_tests_"))
    total_fail = 0
    for name in dict.fromkeys(names):
        name, result, detail, secs = run(name, out)
        if result is None:
            print(f"?? {name}: {detail}")
            total_fail += 1
            continue
        p, f, crashed = result
        status = "CRASH" if crashed else ("ok" if f == 0 else "FAIL")
        print(f"{status:5} {name:10} {p} pass, {f} fail  ({secs:.0f} s)")
        for d in detail:
            print("        " + d)
        total_fail += f + crashed
    print(f"screenshots in {out}")
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
