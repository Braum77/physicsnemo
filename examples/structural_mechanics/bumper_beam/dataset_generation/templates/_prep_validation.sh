#!/bin/bash
set -e
export HOME=/root
source /opt/radioss_venv/bin/activate

BASE=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam
DONE_DIR="$BASE/dataset_done"

echo "--- runs available in dataset_done ---"
ls -d "$DONE_DIR"/run*/ | wc -l

echo "--- 1. rename d3plot files to plain convention (only where not already renamed) ---"
python "$BASE/../common/rename_d3plot.py" --dataset-dir "$DONE_DIR" --base-name Bumper_Beam_AP_meshed

echo "--- 2. restructure global features (uses full summary.json, harmless for not-yet-simulated runs) ---"
cd "$BASE"
python restructure_global_features.py --input "$BASE/dataset/summary.json" --output "$BASE/global_features.json"
python -c "
import json
d = json.load(open('$BASE/global_features.json'))
print('total entries:', len(d))
print('sample run1:', d.get('run1'))
"

echo "--- 3. curator ETL over the 20 done runs -> VTP ---"
cd /opt/physicsnemo-curator/examples/structural_mechanics/crash
python run_etl.py --config-name=crash_etl \
    serialization_format=vtp \
    etl.source.input_dir="$DONE_DIR" \
    serialization_format.sink.output_dir=/tmp/bumper_val_vtp \
    serialization_format.sink.time_step=0.002 \
    etl.processing.num_processes=4

echo "--- output ---"
ls -la /tmp/bumper_val_vtp | head -25
