#!/bin/bash
set -e
export HOME=/root
source /opt/radioss_venv/bin/activate

BASE=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam
DATASET="$BASE/dataset"
DONE_DIR="$BASE/dataset_done"

echo "--- 1. rename new d3plot files (dataset/, the 115 just-finished runs) ---"
python "$BASE/../common/rename_d3plot.py" --dataset-dir "$DATASET" --base-name Bumper_Beam_AP_meshed

echo "--- 2. merge dataset_done/ (20 already-renamed runs) back into dataset/ ---"
for d in "$DONE_DIR"/run*/; do
  name=$(basename "$d")
  if [ ! -d "$DATASET/$name" ]; then
    mv "$d" "$DATASET/$name"
  fi
done

echo "--- 3. total run count in dataset/ (should be 135) ---"
ls -d "$DATASET"/run*/ | wc -l

echo "--- 4. verify every run has a plain 'd3plot' file ---"
missing=0
for d in "$DATASET"/run*/; do
  if [ ! -f "${d}d3plot" ]; then
    echo "MISSING d3plot: $d"
    missing=$((missing+1))
  fi
done
echo "missing count: $missing"

echo "--- 5. restructure global features for the complete set ---"
cd "$BASE"
python restructure_global_features.py --input "$BASE/dataset/summary.json" --output "$BASE/global_features.json"
python -c "
import json
d = json.load(open('$BASE/global_features.json'))
print('total entries:', len(d))
"
