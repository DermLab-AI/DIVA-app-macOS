"""Fetch public demo assets and optionally install DIVA's full regression fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SLIDES = ROOT / "data/sample-slides"
MODELS = ROOT / "workbench/assets/models"
LOCAL = ROOT / ".local"
MIRRORS = {
    "wsi": "https://huggingface.co/datasets/erikgabr/wsi-testdata/resolve/main/",
    "neurodesk": "https://huggingface.co/datasets/neurodeskorg/webapps/resolve/main/",
    "niivue": "https://data.niivue.com/streaming/dicom-wsi/jp2k-33003-1/files/",
}


def fetch(url, path, expected):
    """Reuse files only if they match. Do not replace any mismatched local file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if file != path:
        print("Getting", path.name, flush=True)
        subprocess.run(["curl", "--proto", "=https", "-fsSL", "--retry", "3", "--connect-timeout", "25",
                        "-o", str(file), url], check=True)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {file}")
    if file != path:
        file.rename(path)


def demo_assets():
    name = "CMU-1-Small-Region.svs"
    fetch("https://github.com/pathologyDIVA/DIVA-app/releases/download/v1.2.0/" + name,
          SLIDES / "svs" / name, "ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7")
    # PyTorch's weights-only loader needs the zip serialization of DISK.
    checkpoints = MODELS / "torch/hub/checkpoints"
    fetch("https://huggingface.co/kornia/disk/resolve/main/depth-save-zip.pth",
          checkpoints / "depth-save.pth", "0158f1bb183f16029240adbb28b04ac2bc9d5983078714c422354a43a12ec6ba")
    fetch("https://huggingface.co/kornia/lightglue/resolve/main/disk_lightglue.pth",
          checkpoints / "disk_lightglue_v0-1_arxiv-pth",
          "b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335")
    os.environ["DIVA_DATA"] = str(LOCAL / "setup")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from workbench import features
    model = features.ensure_model(print)
    if model != features.BUNDLED:
        model.rename(features.BUNDLED)
    print("Demo assets ready")


def fixture(item):
    name, (source, checksum) = item
    mirror, key = source.split("/", 1)
    dest = (LOCAL if name.endswith(".zip") else SLIDES) / name
    fetch(MIRRORS[mirror] + quote(key), dest, checksum)
    if dest.suffix == ".zip":
        folder = SLIDES / "other-formats"
        with ZipFile(dest) as archive:
            for member in archive.infolist():
                path = folder / member.filename
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError(member.filename)
                if member.is_dir() or path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def samples():
    from make_ome_samples import make
    files = json.loads(Path(__file__).with_name("macos_samples.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fixture, files.items()))
    for i, source in enumerate(("Leica-1.scn", "Hamamatsu-2.ndpi"), 1):
        folder = SLIDES / "ome-tiff"
        if not any((folder / n).exists() for n in (f"Leica-{i}.ome.tiff", source + ".ome.tiff")):
            make(source)
    print("Regression slides ready")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="install the full multi-gigabyte regression slide set")
    options = parser.parse_args()
    demo_assets()
    if options.samples:
        samples()
