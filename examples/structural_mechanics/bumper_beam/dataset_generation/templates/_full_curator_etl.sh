#!/bin/bash
set -e
export HOME=/root
source /opt/radioss_venv/bin/activate

BASE=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam
cd /opt/physicsnemo-curator/examples/structural_mechanics/crash

python run_etl.py --config-name=crash_etl \
    serialization_format=vtp \
    etl.source.input_dir="$BASE/dataset" \
    serialization_format.sink.output_dir=/tmp/bumper_full_vtp \
    serialization_format.sink.time_step=0.002 \
    etl.processing.num_processes=4

echo "--- output count ---"
ls /tmp/bumper_full_vtp/*.vtp | wc -l
