#!/bin/bash
# Build the website, lericson.se/floorist/, in OUT_DIR (default: build/ in the
# repository): the project page (web/) and the demo (web/demo/) as the page
# only, loading its model from the Hugging Face Hub and onnxruntime-web from
# jsdelivr. Leaves out the demo's tests, tools, node_modules, local model/ and
# vendor/.
#
# Usage: web/build.sh [OUT_DIR [MODEL_BASE]]
#
# MODEL_BASE defaults to https://huggingface.co/lericson/floorist/resolve/main/onnx/.
# Deploy (on moln, ~lericson/project_pages/floorist/ is served at lericson.se/floorist/):
#   rsync -a --delete build/ moln:project_pages/floorist/
set -euo pipefail
web="$(dirname "$(realpath "$0")")"
out="${1:-$web/../build}"
base="${2:-https://huggingface.co/lericson/floorist/resolve/main/onnx/}"

rm -rf "$out"; mkdir -p "$out/demo/js"
cp "$web"/{index.html,*.png,*.mp4} "$out/"
cp "$web"/demo/{index.html,app.js,lib.js,pixi-sound.js,bonk.mp3,*.svg} "$out/demo/"
cp "$web"/demo/js/*.js "$out/demo/js/"
# Point the demo at the published model, before its scripts run.
sed -i.bak "s|<head>|<head>\n    <script>window.FLOORIST_MODEL_BASE = '$base';</script>|" "$out/demo/index.html"
rm "$out/demo/index.html.bak"
grep -q "FLOORIST_MODEL_BASE = '$base'" "$out/demo/index.html"
echo "built $out ($(du -sh "$out" | cut -f1)), demo model from $base"
