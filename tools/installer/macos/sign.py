"""Check native dependencies and sign code from the inside out."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

from macholib.MachO import MachO

APP = Path(__file__).resolve().parents[3] / "build/macos/DIVA.app"
IDENTITY = os.environ.get("DIVA_SIGN_IDENTITY", "-")
FLAGS = ["--timestamp=none"] if IDENTITY == "-" else ["--timestamp", "--options", "runtime"]
MAGIC = {bytes.fromhex(s) for s in ("cffaedfe", "cafebabe", "cafebabf")}


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{args} failed\n{result.stderr}")


def sign(path):
    run("codesign", "--force", "--sign", IDENTITY, *FLAGS, path)


def native_files():
    for path in APP.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as f:
                if f.read(4) in MAGIC:
                    yield path


def prepare(path):
    obj = MachO(str(path))
    arm = next((h for h in obj.headers if h.header.cputype == 0x0100000C), None)
    if not arm:
        raise ValueError(f"No arm64 slice in {path}")
    if len(obj.headers) > 1:
        run("lipo", path, "-thin", "arm64", "-output", path)
    changes = []
    for lc, cmd, data in arm.commands:
        key = lc.get_cmd_name()
        if key == "LC_BUILD_VERSION" and cmd.minos > 15 << 16:
            raise ValueError(f"{path} requires macOS newer than 15.0")
        if key not in ("LC_RPATH", "LC_ID_DYLIB", "LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_REEXPORT_DYLIB"):
            continue
        name = data.rstrip(b"\0").decode()
        if name.startswith(("@", "/System/", "/usr/lib/")) or name == "/usr/lib":
            continue
        if key == "LC_RPATH":
            changes += ["-delete_rpath", name]
        elif key == "LC_ID_DYLIB":
            changes += ["-id", "@rpath/" + path.name]
        else:
            raise ValueError(f"External dependency in {path}: {name}")
    if changes:
        run("install_name_tool", *changes, path)
    if path != APP / "Contents/MacOS/DIVA":
        sign(path)


if __name__ == "__main__":
    files = list(native_files())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(prepare, files))
    sign(APP)
    run("codesign", "--verify", "--deep", "--strict", APP)
    print(f"Verified DIVA.app with {len(files)} arm64 binaries.")
