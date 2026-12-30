"""Build the arm64 application with CPython, the installed DIVA wheels and its public demo."""
from importlib.metadata import distributions
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from tools.installer import build as common
from workbench.branding import APP_VERSION

BASE = ROOT / "build/macos"
CPY = BASE / "python/cpython-3.14.7-macos-aarch64-none"
APP = BASE / "DIVA.app"
CONTENTS = APP / "Contents"
RES = CONTENTS / "Resources"
PY = RES / "runtime"
SITE = PY / "lib/python3.14/site-packages"
SOURCE = RES / "app"
LAUNCHER = CONTENTS / "MacOS/DIVA"
QT = {"QtCore", "QtDBus", "QtGui", "QtWidgets", "QtSvg", "QtTest", "QtNetwork", "QtOpenGL"}
PLUGINS = {"libqcocoa", "libqoffscreen", "libqmacstyle", "libqsvgicon",
           "libqgif", "libqjpeg", "libqwebp", "libqico", "libqsvg", "libqtiff", "libqicns"}
SLIDE = "data/sample-slides/svs/CMU-1-Small-Region.svs"


def run(*args, **kw):
    return subprocess.run(list(map(str, args)), check=True, **kw)


def copy(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy(src, dst)


def package_file(p):
    if ".." in p.parts or p.is_absolute() or p.suffix == ".pyc":
        return False
    if p.parts[:3] in (("pydicom", "data", "test_files"), ("pydicom", "data", "charset_files")):
        return False
    if p.parts[0] == "PySide6":
        if len(p.parts) == 2:
            return (p.suffix == ".py" or p.name.split(".")[0] in QT
                    or p.name.startswith("libpyside6.abi"))
        if p.parts[1:3] == ("Qt", "lib"):
            return p.parts[3].removesuffix(".framework") in QT
        return p.parts[1:3] == ("Qt", "plugins") and p.stem in PLUGINS
    if p.as_posix() == "torch/bin/torch_shm_manager":
        return True
    return common.wanted(p.as_posix())


def stage():
    if not CPY.exists() or sys.version_info[:2] != (3, 14):
        raise RuntimeError("Run the macOS build preparation first")
    if APP.exists():
        if not (RES / "runtime").is_dir() or APP.is_symlink():
            raise RuntimeError(f"Unexpected app in {BASE}")
        shutil.rmtree(APP)
    PY.mkdir(parents=True)
    copy(CPY / "bin/python3.14", PY / "bin/python3.14")
    shutil.copytree(CPY / "lib/python3.14", PY / "lib/python3.14",
                    ignore=shutil.ignore_patterns(*common.SKIP_LIB, "_tkinter*", "ensurepip"))
    # uv sets build_time_vars to its installation path. Resolve it at launch
    # instead so moving DIVA.app never points back to the builder's machine.
    config = PY / "lib/python3.14/_sysconfigdata__darwin_darwin.py"
    config.write_text(config.read_text().replace(str(CPY), "@DIVA_RUNTIME@") + """
import sys
build_time_vars = {key: value.replace("@DIVA_RUNTIME@", sys.base_prefix)
                   if isinstance(value, str) else value for key, value in build_time_vars.items()}
""")
    print("Copying Python packages", flush=True)
    # The current development Qt wheels include binaries targeting macOS 26.
    ui = list(distributions(path=[str(BASE / "ui")]))
    qt_names = {"pyside6-essentials", "shiboken6"}
    if {common.canonical(d.name) for d in ui} != qt_names:
        raise RuntimeError("Prepare the macOS 15 Qt wheels before staging")
    packages = [d for d in common.packages() if common.canonical(d.name) not in qt_names] + ui
    files = {}
    for d in packages:
        for f in d.files or []:
            if not package_file(f):
                continue
            src = Path(f.locate())
            if src.is_file():
                files[SITE / f] = src
    # The local VALIS patch renames some installed files after pip writes RECORD.
    for src in (Path(sys.prefix) / "lib/python3.14/site-packages/valis").rglob("*.py"):
        files[SITE / src.relative_to(Path(sys.prefix) / "lib/python3.14/site-packages")] = src
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(copy, files.values(), files.keys()))
    (SITE / "diva.pth").write_text("../../../../app\n")
    common.STAGE = RES
    common.licenses(packages, PY / "lib/python3.14")
    # Only tracked application files and explicitly selected public assets enter the image.
    tracked = run("git", "ls-files", "--", "workbench", cwd=ROOT,
                  capture_output=True, text=True).stdout.splitlines()
    for rel in tracked + common.DOCS + ["docs/macOS.md", "tools/installer/macos/README.md",
                                       SLIDE, "data/sample-slides/SOURCES.md",
                                       "workbench/assets/models/distillpath-is16-hopt0.onnx",
                                       "workbench/assets/models/torch/hub/checkpoints/depth-save.pth",
                                       "workbench/assets/models/torch/hub/checkpoints/disk_lightglue_v0-1_arxiv-pth"]:
        copy(ROOT / rel, SOURCE / rel)
    with Image.open(ROOT / "workbench/assets/brand/emblem.png") as icon:
        icon.save(RES / "DIVA.icns", format="ICNS")
    info = dict(CFBundleName="DIVA", CFBundleDisplayName="DIVA", CFBundleExecutable="DIVA",
                CFBundleIdentifier="org.pathologydiva.workbench", CFBundleIconFile="DIVA.icns",
                CFBundlePackageType="APPL", CFBundleInfoDictionaryVersion="6.0",
                CFBundleVersion=APP_VERSION, CFBundleShortVersionString=APP_VERSION,
                LSMinimumSystemVersion="15.0", NSHighResolutionCapable=True,
                NSDocumentsFolderUsageDescription="DIVA stores your local slide library and annotations in Documents/DIVA.",
                NSDesktopFolderUsageDescription="Open whole-slide images selected on your Desktop.",
                NSDownloadsFolderUsageDescription="Open whole-slide images selected in Downloads.")
    (CONTENTS / "Info.plist").write_bytes(plistlib.dumps(info))
    lib = CONTENTS / "Frameworks/libpython3.14.dylib"
    copy(CPY / "lib" / lib.name, lib)
    run("install_name_tool", "-id", "@rpath/" + lib.name, lib)
    LAUNCHER.parent.mkdir(exist_ok=True)
    run("xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=15.0", "-O2",
        "-fobjc-arc", "-framework", "Foundation", "-I", CPY / "include/python3.14",
        HERE / "launcher.m", lib, "-Wl,-rpath,@executable_path/../Frameworks", "-o", LAUNCHER)
    # Precompile without embedding the absolute build path or modifying the signed app on launch.
    run(PY / "bin/python3.14", "-IB", "-m", "compileall", "-q", "-j", "6",
        "--invalidation-mode", "unchecked-hash", "-s", RES, PY / "lib/python3.14", SOURCE / "workbench")
    print(f"Staged {len(files)} package files in {APP}", flush=True)


if __name__ == "__main__":
    stage()
