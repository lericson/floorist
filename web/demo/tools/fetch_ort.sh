#!/bin/bash
# Put onnxruntime-web next to the page, in vendor/onnxruntime-web/, so the page
# does not load it from jsdelivr (where it is 15-30 MB per visitor).
#
# Usage: [REGISTRY=https://registry.npmjs.org] web/demo/tools/fetch_ort.sh
#
# REGISTRY is any npm registry; https://registry.npmmirror.com is fast in China.
set -euo pipefail
version=1.31.1
registry="${REGISTRY:-https://registry.npmjs.org}"
demo="$(dirname "$(realpath "$0")")/.."
out="$demo/vendor/onnxruntime-web"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

curl -fL --progress-bar -o "$tmp/ort.tgz" "$registry/onnxruntime-web/-/onnxruntime-web-$version.tgz"
tar xzf "$tmp/ort.tgz" -C "$tmp"
mkdir -p "$out"
cp "$tmp"/package/dist/{ort.wasm.min.mjs,ort.all.min.mjs} "$tmp"/package/dist/ort-wasm-simd-threaded*.{mjs,wasm} \
   "$out/"
ls "$tmp"/package/LICENSE* > /dev/null 2>&1 && cp "$tmp"/package/LICENSE* "$out/"
echo "$version" > "$out/VERSION"
echo "onnxruntime-web $version in $out ($(du -sh "$out" | cut -f1))"
