#!/bin/bash
# Build the public copy of the demo in OUT_DIR: the page only, loading the model
# from the Hugging Face Hub and onnxruntime-web from jsdelivr (no model/ or vendor/).
#
# Usage: demo/tools/build_site.sh OUT_DIR [MODEL_BASE]
#
# MODEL_BASE defaults to https://huggingface.co/lericson/floorist/resolve/main/onnx/.
# Deploy OUT_DIR to lericson.se/floorist/demo/ (~lericson/project_pages/floorist/demo on moln).
set -euo pipefail
(( $# >= 1 )) || { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2; }
out="$1"
base="${2:-https://huggingface.co/lericson/floorist/resolve/main/onnx/}"
demo="$(dirname "$(realpath "$0")")/.."

rm -rf "$out"; mkdir -p "$out/js"
cp "$demo"/{index.html,app.js,lib.js,pixi-sound.js,bonk.mp3,*.svg} "$out/"
cp "$demo"/js/*.js "$out/js/"
# Point the page at the published model, before its scripts run.
sed -i.bak "s|<head>|<head>\n    <script>window.FLOORIST_MODEL_BASE = '$base';</script>|" "$out/index.html"
rm "$out/index.html.bak"
grep -q "FLOORIST_MODEL_BASE = '$base'" "$out/index.html"
echo "built $out ($(du -sh "$out" | cut -f1)), model from $base"
