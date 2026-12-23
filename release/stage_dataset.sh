#!/bin/bash
# Stage the Hugging Face dataset repository lericson/kth-floorplans.
#
# Usage: release/stage_dataset.sh KTH_DIR OUT_DIR
#
# Copies the KTH floor plan XMLs, the split lists, the test paths and the
# dataset card into OUT_DIR. Upload with
#   hf upload lericson/kth-floorplans OUT_DIR . --repo-type=dataset
set -euo pipefail
(( $# == 2 )) || { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2; }
kth_dir="$1" out_dir="$2"
root="$(dirname "$(realpath "$0")")/.."

mkdir -p "$out_dir/floorplans" "$out_dir/splits"
(cd "$kth_dir" && find . -name '*.xml' | sed 's|^\./||' | sort) | while IFS= read -r xml; do
  mkdir -p "$out_dir/floorplans/$(dirname "$xml")"
  cp "$kth_dir/$xml" "$out_dir/floorplans/$xml"
done
cp "$root/splits/train.txt" "$root/splits/test.txt" "$out_dir/splits/"
rm -rf "$out_dir/splits/test_paths"
cp -R "$root/splits/test_paths" "$out_dir/splits/test_paths"
cp "$root/release/dataset_card.md" "$out_dir/README.md"
echo "staged $(find "$out_dir/floorplans" -name '*.xml' | wc -l | tr -d ' ') floor plans," \
     "$(ls "$out_dir/splits/test_paths" | wc -l | tr -d ' ') test path files in $out_dir"
