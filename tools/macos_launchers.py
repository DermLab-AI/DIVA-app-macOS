"""Build two small Finder launchers next to the local Python environment."""
from pathlib import Path
import plistlib
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workbench.branding import APP_VERSION


def launcher(name, demo=False):
    bundle = ROOT / (name + ".app") / "Contents"
    for part in ("MacOS", "Resources"):
        (bundle / part).mkdir(exist_ok=True, parents=True)
    info = dict(CFBundleName=name, CFBundleDisplayName=name, CFBundleExecutable="DIVA",
                CFBundleIdentifier="org.pathologydiva.local" + (".demo" if demo else ".workbench"),
                CFBundleIconFile="DIVA.icns", CFBundlePackageType="APPL",
                CFBundleVersion=APP_VERSION, CFBundleShortVersionString=APP_VERSION,
                NSHighResolutionCapable=True)
    (bundle / "Info.plist").write_bytes(plistlib.dumps(info))
    with Image.open(ROOT / "workbench/assets/brand/emblem.png") as image:
        image.save(bundle / "Resources/DIVA.icns", format="ICNS")
    runner = bundle / "MacOS/DIVA"
    runner.write_text('''#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
mkdir -p .local
export PYTHONNOUSERSITE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export NUMBA_CACHE_DIR="$PWD/.local/numba-cache"
exec "$PWD/.venv/bin/python" -E -s -m workbench''' + (" --demo" if demo else "")
                      + (' >> .local/demo-launch.log 2>&1\n' if demo else ' >> .local/launch.log 2>&1\n'))
    runner.chmod(0o755)
    print("Created", bundle.parent)


if __name__ == "__main__":
    launcher("DIVA")
    launcher("DIVA Demo", demo=True)
