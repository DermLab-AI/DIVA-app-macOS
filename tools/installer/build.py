"""Builds DIVA's Windows installer: everything DIVA needs in one folder (Python, packages, models), checked, then packed
into dist/DIVA-Setup-<version>.exe with Inno Setup.

    .venv\\Scripts\\python tools\\installer\\build.py            all of it
    .venv\\Scripts\\python tools\\installer\\build.py stage      only make the folder, build/DIVA
    .venv\\Scripts\\python tools\\installer\\build.py check      only check that folder
    .venv\\Scripts\\python tools\\installer\\build.py pack       only pack it

Run it with DIVA's own environment, the alignment packages installed too (README): the packages are copied from it, so the
installer holds exactly the versions DIVA was tested with. The embeddings model comes from Documents/DIVA/models and the
alignment's two networks from PyTorch's cache: use both features once first. See README.md in this folder."""
import collections
import importlib.metadata as md
import os
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD, STAGE, DIST = ROOT / "build", ROOT / "build" / "DIVA", ROOT / "dist"
sys.path.insert(0, str(ROOT))
from workbench.branding import APP_FULL_NAME, APP_NAME, APP_VERSION  # noqa: E402

# ---- what goes in
NOT_PACKAGES = {"timm", "huggingface-hub", "hf-xet", "safetensors",             # only make the embeddings model, which comes ready
                "pyside6", "pyside6-addons", "pyside6-pdf", "pyside6-webengine"}   # DIVA uses the Essentials only
ALSO = ["torchvision", "pyside6-essentials", "valis-wsi"]                       # needed, but not named in the requirements files
QT = ("QtCore", "QtGui", "QtWidgets", "QtSvg")
QT_PLUGINS = ("platforms/qwindows", "styles/", "imageformats/", "iconengines/")
QT_IMAGES = ("qgif", "qico", "qjpeg", "qsvg", "qwebp")
# Microsoft's C++ runtime, from this computer's (one version throughout), put beside python.exe, so nobody has to install it
RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
           "vcruntime140_threads.dll", "concrt140.dll", "vcomp140.dll")
SKIP_LIB = {"test", "idlelib", "tkinter", "turtledemo", "site-packages", "__pycache__", "turtle.py"}
SKIP_DLL = re.compile(r"(?i)^(_tkinter|tcl|libtommath|zlib1|python\.cat)")
SKIP_FILE = [re.compile(p, re.I) for p in (
    r"/(tests?|__pycache__)/", r"\.(lib|pdb|exp|a|cmake|pc|h|hpp|cuh|pyx|pxd|c|cpp|f90)$", r"^torch/(include|share|bin|test)/",
    r"^cv2/opencv_videoio_ffmpeg", r"^colour/(htmlcov|examples)/", r"^bin/", r"\.dist-info/(RECORD|INSTALLER|REQUESTED|direct_url\.json)$",
    r"^\.\./")]
KEEP_FILE = re.compile(r"\.dist-info/")          # license files can sit under any name
DOCS = ["README.md", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "requirements-train.txt", "docs/user-guide.md",
        "docs/how-it-works.md", "docs/logo.png", "tools/valis/README.md", "tools/valis/patch_valis.py"]
MODELS = {"distillpath-is16-hopt0.onnx": Path.home() / "Documents" / APP_NAME / "models" / "distillpath-is16-hopt0.onnx",
          "torch/hub/checkpoints/depth-save.pth": Path.home() / ".cache/torch/hub/checkpoints/depth-save.pth",
          "torch/hub/checkpoints/disk_lightglue_v0-1_arxiv-pth":
              Path.home() / ".cache/torch/hub/checkpoints/disk_lightglue_v0-1_arxiv-pth"}
# imports that may be missing: optional parts their packages do without
OPTIONAL_DLLS = re.compile(r"(?i)^(tbb12|jetraw|dpcore|heif|jxs)\.dll")


def say(text):
    print(text, flush=True)


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def packages():
    """[distribution] DIVA needs, from the requirements files and what those packages ask for."""
    from packaging.requirements import Requirement
    have = {canonical(d.metadata["Name"]): d for d in md.distributions()}
    todo = [canonical(n) for n in ALSO]
    for f in ("requirements.txt", "requirements-align.txt"):
        for line in (ROOT / f).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                todo.append(canonical(Requirement(line).name))
    seen = {}
    while todo:
        n = todo.pop()
        if n in seen or n in NOT_PACKAGES or n not in have:            # (not there: VALIS's Java and .czi packages, left out)
            continue
        seen[n] = have[n]
        for r in have[n].requires or []:
            r = Requirement(r)
            if r.marker is None or r.marker.evaluate({"extra": ""}):
                todo.append(canonical(r.name))
    return [seen[n] for n in sorted(seen)]


def wanted(rel):
    """Whether a package's file goes in."""
    low = "/" + rel
    if KEEP_FILE.search(rel):
        return not SKIP_FILE[-2].search(rel)
    if rel.startswith("PySide6/"):
        name = rel[8:]
        if name.startswith("plugins/"):
            p = name[8:]
            return p.startswith(QT_PLUGINS) and (not p.startswith("imageformats/") or p[13:].startswith(QT_IMAGES))
        return bool(re.match(rf"({'|'.join(QT)})\.pyd$|Qt6({'|'.join(q[2:] for q in QT)})\.dll$|pyside6\.abi3\.dll$|[a-z_]+\.py$", name))
    return not any(p.search(low if p.pattern.startswith("/") else rel) for p in SKIP_FILE)


PLACED, CHANGED = set(), []       # every file that belongs in the folder; the Python files copied anew


def copy_all(pairs):
    """Copy (from, to) pairs, leaving alone what is there already and the same."""
    for d in {t.parent for _s, t in pairs}:
        d.mkdir(parents=True, exist_ok=True)

    def one(pair):
        src, dst = pair
        a = src.stat()
        try:
            b = dst.stat()
            same = a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 0.01
        except OSError:
            same = False
        if not same:
            shutil.copy2(src, dst)
        return same
    with ThreadPoolExecutor(4) as pool:
        CHANGED.extend(t for (_s, t), same in zip(pairs, pool.map(one, pairs)) if not same and t.suffix == ".py")
    PLACED.update(t for _s, t in pairs)


def compile_all(py):
    """Every Python file compiled, so DIVA starts as quickly the first time and nothing is written while it runs."""
    todo = {True: [], False: []}
    changed = set(CHANGED)
    for f in [f for f in PLACED if f.suffix == ".py"]:
        c = f.parent / "__pycache__" / f"{f.stem}.cpython-3{sys.version_info[1]}.pyc"
        if f in changed or not c.exists():
            todo[f.is_relative_to(STAGE / "workbench")].append(str(f))
        PLACED.add(c)
    # the packages' files don't change, so theirs are never checked again; DIVA's are, so that you can change its code.
    # (-s: no path of this computer in them; -B: nor in those of the modules the compiling itself uses)
    for mine, mode in ((False, "unchecked-hash"), (True, "checked-hash")):
        def part(k):                                                # a quarter of them (a list is compiled one by one)
            if not todo[mine][k::4]:                               # (with an empty list it would compile Python's own library)
                return ""
            names = BUILD / f"compile{k}.txt"
            names.write_text("\n".join(todo[mine][k::4]), encoding="utf-8")
            r = subprocess.run([str(py / "python.exe"), "-I", "-B", "-m", "compileall", "-q", "-f", "-s", str(STAGE),
                                "--invalidation-mode", mode, "-i", str(names)], capture_output=True, text=True)
            names.unlink()
            return r.stdout if r.returncode else ""
        if todo[mine]:
            with ThreadPoolExecutor(4) as pool:
                failed = "".join(pool.map(part, range(4)))
            say(f"  {len(todo[mine]):,} files" + (f", some not:\n{failed[-600:]}" if failed else ""))


def stage():
    PLACED.clear(), CHANGED.clear()
    py, base = STAGE / "python", Path(sys.base_prefix)
    say(f"Python {sys.version.split()[0]}")
    pairs = [(base / n, py / n) for n in ("python.exe", "pythonw.exe", "python3.dll", f"python3{sys.version_info[1]}.dll",
                                          "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")]
    pairs += [(f, py / "DLLs" / f.name) for f in (base / "DLLs").iterdir() if f.is_file() and not SKIP_DLL.match(f.name)]
    for f in (base / "Lib").rglob("*"):
        r = f.relative_to(base / "Lib")
        if f.is_file() and r.parts[0] not in SKIP_LIB and "__pycache__" not in r.parts:
            pairs.append((f, py / "Lib" / r))
    copy_all(pairs)
    site, pairs, sizes = py / "Lib" / "site-packages", [], collections.Counter()
    ds = packages()
    say(f"{len(ds)} packages")
    for d in ds:
        n = len(pairs)
        for f in d.files or []:
            rel = str(f).replace("\\", "/")
            src = Path(f.locate())
            if wanted(rel) and src.is_file():
                pairs.append((src, site / rel))
                sizes[d.metadata["Name"]] += src.stat().st_size
        if len(pairs) == n:
            sys.exit(f"nothing to copy for {d.metadata['Name']}")
    copy_all(pairs)
    system = Path(os.environ["SystemRoot"]) / "System32"
    if not all((system / n).exists() for n in RUNTIME):
        sys.exit("install the Microsoft Visual C++ Redistributable (x64) first: its files go into the installer")
    copy_all([(system / n, py / n) for n in RUNTIME])
    say(f"  {sum(sizes.values()) / 1e6:,.0f} MB: " + ", ".join(f"{n} {s / 1e6:.0f}" for n, s in sizes.most_common(8)))
    say("DIVA")
    app = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "workbench"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split("\n")
    copy_all([(ROOT / n, STAGE / n) for n in {*app, *DOCS} if n and (ROOT / n).exists()])
    for n, src in MODELS.items():
        if not src.exists():
            sys.exit(f"{src} isn't here: use DIVA's embeddings and Align slides once, then try again")
    copy_all([(src, STAGE / "workbench" / "assets" / "models" / n) for n, src in MODELS.items()])
    licenses(ds, base)
    pictures()
    say("compiling")
    compile_all(py)
    extra = [f for f in STAGE.rglob("*") if f.is_file() and f not in PLACED]
    for f in extra:
        f.unlink()
    for d in sorted((d for d in STAGE.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
        if not any(d.iterdir()):
            d.rmdir()
    say(f"ready: {STAGE}" + (f" ({len(extra)} old files removed)" if extra else ""))


def licenses(ds, base):
    """licenses/: every package's own license texts, and those of what isn't a package."""
    out = STAGE / "licenses"
    pairs = [(base / "LICENSE.txt", out / "Python" / "LICENSE.txt")]
    pairs += [(f, out / "Qt and PySide6" / f.name) for f in (HERE / "licenses").glob("*GPL-3.0.txt")]
    for d in ds:
        name, found = f"{d.metadata['Name']} {d.version}", False
        own = next((str(f).replace("\\", "/").split("/")[0] for f in d.files or [] if f.name == "METADATA" and len(f.parts) == 2), "")
        for f in d.files or []:
            rel = str(f).replace("\\", "/")
            if re.search(r"(?i)(licen[sc]e|copying|copyright|notice|patents|public-domain|authors)[^/]*$", rel) \
                    and not rel.endswith((".py", ".pyc", ".pyi", ".html", "Qt-Commercial.txt")) and Path(f.locate()).is_file():
                # (a package's own texts at the top, those of packages inside it under their own folders)
                pairs.append((Path(f.locate()), out / name / re.sub(rf"^{re.escape(own)}/(licenses/)?", "", rel)))
                found = True
        if canonical(d.metadata["Name"]) in ("pyside6-essentials", "shiboken6", "pyvips-binary"):
            pairs += [(HERE / "licenses" / "LGPL-3.0.txt", out / name / "LGPL-3.0.txt")]
        elif not found:
            spdx = (d.metadata.get("License-Expression") or d.metadata.get("License") or "") + " ".join(d.metadata.get_all("Classifier") or [])
            if "Apache" not in spdx:
                sys.exit(f"no license text for {name}: {spdx[:80]!r}")
            pairs.append((ROOT / "LICENSE", out / name / "LICENSE.txt"))         # (the Apache License 2.0, DIVA's own)
    texts = {}
    for src, dst in pairs:                                       # (numpy brings two of its texts twice)
        if texts.setdefault(dst, src) != src and texts[dst].read_bytes() != src.read_bytes():
            sys.exit(f"two different license texts would be {dst.relative_to(out)}")
    copy_all([(src, dst) for dst, src in texts.items()])
    say(f"licenses of {len(ds) + 1} packages, {len(texts)} texts")


def pictures():
    """The installer's icon and pictures, from DIVA's logo."""
    from PIL import Image
    brand = ROOT / "workbench" / "assets" / "brand"
    small, big = Image.open(brand / "mark-small.png").convert("RGBA"), Image.open(brand / "emblem.png").convert("RGBA")
    ico = STAGE / "workbench" / "assets" / "brand" / "diva.ico"
    sizes = (16, 20, 24, 32, 40, 48, 64, 128, 256)
    frames = [(small if s <= 64 else big).resize((s, s), Image.LANCZOS) for s in sizes]
    frames[-1].save(ico, sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    PLACED.add(ico)
    word = Image.open(brand / "wordmark.png").convert("RGBA")
    side = Image.new("RGBA", (328, 628), (15, 14, 17, 255))                 # beside the welcome and finished pages
    w = word.resize((264, round(word.height * 264 / word.width)), Image.LANCZOS)
    side.alpha_composite(w, ((328 - 264) // 2, (628 - w.height) // 2))
    side.convert("RGB").save(BUILD / "wizard.bmp")
    corner_picture(small).save(BUILD / "wizard-small.png")


def corner_picture(mark):
    """The emblem in the top right corner of the installer's other pages, with a margin around it."""
    from PIL import Image
    corner = Image.new("RGBA", (110, 110), (255, 255, 255, 0))
    corner.alpha_composite(mark.resize((82, 82), Image.LANCZOS), (14, 14))
    return corner


# ---------------------------------------------------------------- checking the folder
def dll_imports(path):
    """The DLL names a Windows program or library asks for (also those it loads on first use)."""
    b = path.read_bytes()
    if b[:2] != b"MZ":
        return []
    pe = struct.unpack_from("<I", b, 60)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        return []
    sections, opt = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    o = pe + 24
    dirs = o + (112 if struct.unpack_from("<H", b, o)[0] == 0x20B else 96)
    table = [struct.unpack_from("<IIII", b, o + opt + 40 * k + 8) for k in range(sections)]

    def at(rva):
        for size, va, raw, start in table:
            if va <= rva < va + max(size, raw):
                return start + rva - va
        return None
    out = []
    for index, step, name_at in ((1, 20, 12), (13, 32, 4)):
        rva = struct.unpack_from("<I", b, dirs + 8 * index)[0]
        p = at(rva) if rva else None
        while p is not None and p + step <= len(b):
            n = struct.unpack_from("<I", b, p + name_at)[0]
            q = at(n) if n else None
            if q is None:
                break
            out.append(b[q:b.index(b"\0", q)].decode("ascii", "replace"))
            p += step
    return out


def check():
    bad = []
    files = [f for f in STAGE.rglob("*") if f.is_file()]
    say(f"{len(files):,} files, {sum(f.stat().st_size for f in files) / 1e6:,.0f} MB")
    # every library finds what it needs on a computer with nothing but Windows
    system = Path(os.environ["SystemRoot"]) / "System32"
    vc = re.compile(r"(?i)^(msvcp|vcruntime|concrt|vcomp|vccorlib|vcamp|mfc)\d")
    ours = {f.name.lower() for f in files if f.suffix.lower() in (".dll", ".pyd", ".exe")}
    binaries = [f for f in files if f.suffix.lower() in (".dll", ".pyd", ".exe")]
    missing = collections.defaultdict(set)
    with ThreadPoolExecutor(4) as pool:
        for f, names in zip(binaries, pool.map(dll_imports, binaries)):
            for n in names:
                if n.lower() in ours or re.match(r"(?i)(api|ext)-ms-", n) or (not vc.match(n) and (system / n).exists()):
                    continue
                (missing[n] if not OPTIONAL_DLLS.match(n) else missing["(optional) " + n]).add(f.relative_to(STAGE).as_posix())
    for n, users in sorted(missing.items()):
        say(f"  {n} isn't in the folder: {', '.join(sorted(users)[:3])}")
        if not n.startswith("(optional)"):
            bad.append(n)
    say(f"{len(binaries)} programs and libraries: " + ("all find what they need" if not bad else f"missing {', '.join(bad)}"))
    # nothing of this computer in it
    name = Path.home().name.lower().encode()
    home = re.compile(rb"users[\\/]+" + re.escape(name) + rb"\b")

    def private(f):
        b = f.read_bytes().lower()
        return name in b and bool(home.search(b))                 # (the first test is quick)
    with ThreadPoolExecutor(4) as pool:
        named = [f for f, hit in zip(files, pool.map(private, files)) if hit]
    for f in named[:10]:
        say(f"  this computer's user folder is named in {f.relative_to(STAGE).as_posix()}")
    if named:
        bad.append("user folder")
        say(f"  ... in {len(named)} files")
    for n in ("internal", "tests", "data", ".git"):
        if (STAGE / n).exists():
            bad.append(n)
            say(f"  {n} doesn't belong in it")
    if bad:
        sys.exit(1)
    say("nothing private in it")


def compiler():
    """Inno Setup's compiler."""
    for base in (os.environ.get("ISCC"), *(Path(os.environ.get(v, "C:/")) / s for v, s in (
            ("ProgramFiles", "Inno Setup 7/ISCC.exe"), ("ProgramFiles(x86)", "Inno Setup 7/ISCC.exe"),
            ("LOCALAPPDATA", "Programs/Inno Setup 7/ISCC.exe"), ("ProgramFiles(x86)", "Inno Setup 6/ISCC.exe")))):
        if base and Path(base).exists():
            return str(base)
    sys.exit("Inno Setup isn't installed (https://jrsoftware.org/isdl.php), or say where ISCC.exe is in ISCC")


def pack():
    DIST.mkdir(exist_ok=True)
    subprocess.run([compiler(), "/Qp", f"/DAppName={APP_NAME}", f"/DAppFullName={APP_FULL_NAME}", f"/DAppVersion={APP_VERSION}",
                    f"/DStage={STAGE}", f"/DBuild={BUILD}", f"/O{DIST}", str(HERE / "diva.iss")], check=True)
    f = DIST / f"{APP_NAME}-Setup-{APP_VERSION}.exe"
    import hashlib
    h = hashlib.sha256()
    with open(f, "rb") as s:
        while part := s.read(1 << 22):
            h.update(part)
    (DIST / (f.name + ".sha256")).write_text(f"{h.hexdigest()}  {f.name}\n", encoding="ascii", newline="\n")
    say(f"{f} ({f.stat().st_size / 1e6:,.0f} MB)\nSHA-256 {h.hexdigest()}")


if __name__ == "__main__":
    for what in sys.argv[1:] or ["stage", "check", "pack"]:
        {"stage": stage, "check": check, "pack": pack}[what]()
