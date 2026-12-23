#!/bin/bash
# Stage the Hugging Face model repository lericson/floorist.
#
# Usage: release/stage_model.sh PRETRAINED_DIR OUT_DIR
#
# PRETRAINED_DIR holds base_model/model.pt and no_windows/model.pt (the 2023
# checkpoints). Writes config.json and model.safetensors for the main model at
# the top of OUT_DIR and for the no-window model in OUT_DIR/nowindow, and the
# model card. Upload with
#   hf upload lericson/floorist OUT_DIR .
set -euo pipefail
(( $# == 2 )) || { sed -n '2,10s/^# \{0,1\}//p' "$0"; exit 2; }
pretrained="$(realpath "$1")" out_dir="$2"
root="$(dirname "$(realpath "$0")")/.."
python="${PYTHON:-python3}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$out_dir"
"$python" -m floorist.hub --model=floorist          --training=default \
  --training.model_filename="$pretrained/base_model/model.pt" "$out_dir"
"$python" -m floorist.hub --model=floorist_nowindow --training=default \
  --training.model_filename="$pretrained/no_windows/model.pt" "$out_dir/nowindow"
cp "$root/release/model_card.md" "$out_dir/README.md"
