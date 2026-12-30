#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 || ! -x .venv/bin/python ]]; then
    echo "Run tools/setup_macos.sh on Apple silicon first." >&2
    exit 1
fi
if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != --offline) ]]; then
    echo "Usage: $0 [--offline]" >&2
    exit 2
fi

base="$PWD/build/macos"
tools="$base/tools/bin"
src=tools/installer/macos
mkdir -p "$base" dist
if [[ ${1:-} != --offline ]]; then
    .venv/bin/python -m venv "$base/tools"
    "$tools/python" -m pip install 'uv==0.14.0' 'dmgbuild==2.0.0' 'macholib==1.16.4'
    "$tools/uv" python install 3.14.7 --install-dir "$base/python" --no-bin
    "$tools/python" -m pip install --upgrade --no-compile --only-binary=:all: \
        --target "$base/ui" 'PySide6-Essentials==6.10.2'
fi
.venv/bin/python "$src/build.py"
"$tools/python" "$src/sign.py"
.venv/bin/python "$src/layout.py"
version=$(.venv/bin/python -c 'from workbench.branding import APP_VERSION; print(APP_VERSION)')
name="DIVA-$version-arm64.dmg"
"$tools/dmgbuild" -s "$src/dmg_settings.py" DIVA "$base/$name"
if [[ ${DIVA_SIGN_IDENTITY:--} != "-" ]]; then
    codesign --force --sign "$DIVA_SIGN_IDENTITY" --timestamp "$base/$name"
fi
hdiutil verify "$base/$name"
mv "$base/$name" dist/
(cd dist && shasum -a 256 "$name" > "$name.sha256")
echo "Built dist/$name"
