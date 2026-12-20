#!/bin/bash
# Generate a Floorist training dataset from the KTH floor plan XML files.
#
# Usage: [SEED=0] ./make_dataset.sh CONFIG KTH_DIR OUT_DIR [--device=DEV]
#
# For example:
#   ./make_dataset.sh exp_1a_121/config.py ds/kth_floorplans ds/dataset_15x15_121x121
#
# Steps:
#   1. floorist.lisa simulates a robot with a LIDAR driving along sampled paths
#      in each floor plan, storing occupancy grids and nearby wall segments in
#      KTH_DIR/<building>/<plan>/lidar_samples.
#   2. floorist.g2.annotate_ms recovers input segments from each occupancy grid
#      with marching squares, and computes the segments to predict.
#   3. Each sample directory is symlinked into OUT_DIR/<building>_<plan>.

set -euo pipefail

if (( $# < 3 )); then
  sed -n '2,15s/^# \{0,1\}//p' "$0"
  exit 2
fi

config="$(realpath "$1")"
kth_dir="$(realpath "$2")"
out_dir="$3"
shift 3

python="${PYTHON:-python3}"
export CONFIG="$config"
export PYTHONPATH="$(dirname "$(realpath "$0")")${PYTHONPATH:+:$PYTHONPATH}"

xmls=()
while IFS= read -r -d '' xml; do
  xmls+=( "$xml" )
done < <(find "$kth_dir" -name '*.xml' -print0 | sort -z)
echo "found ${#xmls[@]} floor plans in $kth_dir"

log_dir="$out_dir.logs"
mkdir -p "$log_dir"

(cd "$log_dir" && "$python" -m floorist.lisa --seed="${SEED:-0}" -o lidar_samples "${xmls[@]}")

sample_dirs=()
for xml in "${xmls[@]}"; do
  sample_dirs+=( "${xml%.xml}/lidar_samples" )
done

(cd "$log_dir" && "$python" -m floorist.g2.annotate_ms "$@" "${sample_dirs[@]}")

mkdir -p "$out_dir"
for dir in "${sample_dirs[@]}"; do
  plan_dir="$(dirname "$dir")"
  name="$(basename "$(dirname "$plan_dir")")_$(basename "$plan_dir")"
  ln -sfn "$dir" "$out_dir/$name"
done
echo "linked ${#sample_dirs[@]} sample directories into $out_dir"
