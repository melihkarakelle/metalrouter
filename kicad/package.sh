#!/bin/sh
# Builds the KiCad Plugin and Content Manager (PCM) package:
#   kicad/package.sh   ->  dist/MetalRouter-kicad-<version>.zip  (KiCad: Plugin and Content Manager > Install from File)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
VERSION=$(python3 -c "import json;print(json.load(open('$HERE/metadata.json'))['versions'][0]['version'])")
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/plugins/router" "$STAGE/resources"
cp "$HERE"/plugins/*.py "$HERE/plugins/icon_24x24.png" "$STAGE/plugins/"
cp "$ROOT"/metalrouter.py "$ROOT"/dsn.py "$ROOT"/grid.py "$ROOT"/kernels.metal "$ROOT"/requirements.txt \
   "$ROOT"/LICENSE "$STAGE/plugins/router/"
cp "$HERE/resources/icon.png" "$STAGE/resources/"
# the metadata inside the archive carries only its own version entry
python3 - "$HERE/metadata.json" "$STAGE/metadata.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m['versions'] = m['versions'][:1]
json.dump(m, open(sys.argv[2], 'w'), indent=2)
PY
mkdir -p "$ROOT/dist"
out="$ROOT/dist/MetalRouter-kicad-$VERSION.zip"
rm -f "$out"
(cd "$STAGE" && zip -qr -X "$out" metadata.json plugins resources -x '*/__pycache__/*' '*.log' 'plugins/settings.json')
echo "wrote $out ($(du -h "$out" | cut -f1))"
