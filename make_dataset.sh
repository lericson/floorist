#!/bin/bash
# Generate a Floorist training dataset from the KTH floor plan XML files.
#
# Usage: [SEED=0] ./make_dataset.sh KTH_DIR OUT_DIR [--config=FILE] [OVERRIDES...]
#
# OVERRIDES are config overrides such as --dataset=kth_30m or --device=cpu,
# passed to floorist.lisa. For example:
#   ./make_dataset.sh ds/kth_floorplans ds/dataset_15x15_121x121
#   ./make_dataset.sh ds/kth_floorplans ds/dataset_30x30_121x121 --dataset=kth_30m
#
# floorist.lisa simulates a robot with a LIDAR driving along sampled paths in
# each floor plan. For each pose it renders an occupancy grid, recovers input
# segments from it with marching squares (floorist.g2.annotate_ms), and finds
# the wall segments to predict. Each floor plan becomes one Arrow file,
# OUT_DIR/<building>_<plan>.arrow (see floorist/dataset.py). Logs and the
# resolved config go in OUT_DIR.logs.

set -euo pipefail

if (( $# < 2 )); then
  sed -n '2,16s/^# \{0,1\}//p' "$0"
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

mkdir -p "$out_dir"
out_dir="$(realpath "$out_dir")"
log_dir="$out_dir.logs"
mkdir -p "$log_dir"

(cd "$log_dir" && "$python" -m floorist.lisa --seed="${SEED:-0}" -o "$out_dir" ${opts[@]+"${opts[@]}"} "${xmls[@]}")
echo "wrote $(find "$out_dir" -maxdepth 1 -name '*.arrow' | wc -l | tr -d ' ') dataset files to $out_dir"
