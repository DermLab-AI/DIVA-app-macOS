"""Smoke test a standalone app copied off the image, with a clean library and PATH."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = Path(sys.argv[1]).resolve()
BIN = BUNDLE / "Contents/MacOS/DIVA"
RES = BUNDLE / "Contents/Resources"
PY = RES / "runtime/bin/python3.14"
SOURCE = RES / "app"
SLIDE = SOURCE / "data/sample-slides/svs/CMU-1-Small-Region.svs"


def native(home, env, demo):
    folder = home / "Library/Application Support/DIVA/Demo" if demo else home / "library"
    args = [BIN] + (["--demo"] if demo else [])
    with subprocess.Popen(args, env=env, cwd=home) as app:
        try:
            for _ in range(300):
                if app.poll() is not None:
                    raise RuntimeError(f"{args} exited with {app.returncode}")
                log = next((folder / "logs").glob("session*.log"), None)
                contents = log.read_text(errors="replace") if log else ""
                if "[ERROR]" in contents:
                    raise RuntimeError(contents[-2000:])
                if "[start] ready" in contents and (not demo or "shown: " + SLIDE.name in contents):
                    print("PASS native", "demo" if demo else "workbench", flush=True)
                    return
                time.sleep(0.2)
            raise RuntimeError("Timed out waiting for launch. " + contents[-2000:])
        finally:
            app.terminate()


def check(home):
    env = dict(HOME=str(home), DIVA_DATA=str(home / "library"),
               PATH="/usr/bin:/bin:/usr/sbin:/sbin", TMPDIR=str(home),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               NUMBA_CACHE_DIR=str(home / "numba"), MPLCONFIGDIR=str(home / "mpl"),
               HF_HUB_OFFLINE="1")
    native(home, env, False)
    native(home, env, True)
    subprocess.run([PY, "-IB", ROOT / "tests/demo_check.py", SOURCE, ROOT / "build/macos/screens"],
                   check=True, cwd=home, env=env, timeout=360)
    subprocess.run([PY, "-IB", "-c", """
from workbench.branding import mac_launcher
import torch
assert mac_launcher()
assert torch.ones(4, device="mps").sum().item() == 4
print("PASS Apple Metal tensor computation")
"""], check=True, cwd=home, env=env)
    second = home / "copy.svs"
    shutil.copyfile(SLIDE, second)
    job = home / "job.json"
    job.write_text(json.dumps(dict(slides=[str(SLIDE), str(second)], reference=str(SLIDE), work=str(home / "align"))))
    env["TORCH_HOME"] = str(SOURCE / "workbench/assets/models/torch")
    subprocess.run([PY, "-IB", "-m", "workbench.align_worker", job], check=True, cwd=home, env=env, timeout=360)
    if not (home / "align/result.npz").is_file():
        raise RuntimeError("Alignment produced no output")
    print("PASS alignment")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="DIVA test ") as home:
        check(Path(home))
    subprocess.run(["codesign", "--verify", "--deep", "--strict", BUNDLE], check=True)
    print("PASS signature and bundle integrity after tests")
