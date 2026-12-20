#!/bin/bash
# Generate a Floorist training dataset from the KTH floor plan XML files.
#
# Usage: [SEED=0] ./make_dataset.sh KTH_DIR OUT_DIR [--config=FILE] [OVERRIDES...]
#
# OVERRIDES are config overrides such as --dataset=kth_30m or --device=cpu,
# passed to both steps. For example:
#   ./make_dataset.sh ds/kth_floorplans ds/dataset_15x15_121x121
#   ./make_dataset.sh ds/kth_floorplans ds/dataset_30x30_121x121 --dataset=kth_30m
#
# Steps:
#   1. floorist.lisa simulates a robot with a LIDAR driving along sampled paths
#      in each floor plan, storing occupancy grids and nearby wall segments in
#      KTH_DIR/<building>/<plan>/lidar_samples.
#   2. floorist.g2.annotate_ms recovers input segments from each occupancy grid
#      with marching squares, and computes the segments to predict.
#   3. Each sample directory is symlinked into OUT_DIR/<building>_<plan>.

set -euo pipefail

if (( $# < 2 )); then
  sed -n '2,17s/^# \{0,1\}//p' "$0"
  exit 2
fi

kth_dir="$(realpath "$1")"
out_dir="$2"
shift 2

# The steps run in the log directory, so make --config absolute.
opts=()
for opt; do
  case "$opt" in
    --config=*) opts+=( "--config=$(realpath "${opt#--config=}")" ) ;;
    *)          opts+=( "$opt" ) ;;
  esac
done

python="${PYTHON:-python3}"
export PYTHONPATH="$(dirname "$(realpath "$0")")${PYTHONPATH:+:$PYTHONPATH}"

xmls=()
while IFS= read -r -d '' xml; do
  xmls+=( "$xml" )
done < <(find "$kth_dir" -name '*.xml' -print0 | sort -z)
echo "found ${#xmls[@]} floor plans in $kth_dir"

log_dir="$out_dir.logs"
mkdir -p "$log_dir"

(cd "$log_dir" && "$python" -m floorist.lisa --seed="${SEED:-0}" -o lidar_samples ${opts[@]+"${opts[@]}"} "${xmls[@]}")

sample_dirs=()
for xml in "${xmls[@]}"; do
  sample_dirs+=( "${xml%.xml}/lidar_samples" )
done

(cd "$log_dir" && "$python" -m floorist.g2.annotate_ms ${opts[@]+"${opts[@]}"} "${sample_dirs[@]}")

mkdir -p "$out_dir"
for dir in "${sample_dirs[@]}"; do
  plan_dir="$(dirname "$dir")"
  name="$(basename "$(dirname "$plan_dir")")_$(basename "$plan_dir")"
  ln -sfn "$dir" "$out_dir/$name"
done
echo "linked ${#sample_dirs[@]} sample directories into $out_dir"
