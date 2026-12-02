#!/bin/bash
set -e
export HOME=/root
source /opt/radioss_venv/bin/activate

# Rename to plain d3plot* convention (mimic rename_d3plot.py for this single test run)
PARENT_DIR=/tmp/bumper_smoke_parent
RUN_DIR="$PARENT_DIR/run1"
rm -rf "$PARENT_DIR"
mkdir -p "$RUN_DIR"
cd /tmp/bumper_smoke
for f in Bumper_Beam_AP_meshed.d3plot*; do
  suffix="${f#Bumper_Beam_AP_meshed.d3plot}"
  cp "$f" "$RUN_DIR/d3plot${suffix}"
done
echo "--- run1 layout ---"
ls "$RUN_DIR" | head -5

cd /opt/physicsnemo-curator/examples/structural_mechanics/crash
echo "--- running ETL ---"
python run_etl.py --config-name=crash_etl \
    serialization_format=vtp \
    etl.source.input_dir="$PARENT_DIR" \
    serialization_format.sink.output_dir=/tmp/bumper_smoke_vtp \
    serialization_format.sink.time_step=0.002 \
    etl.processing.num_processes=1

echo "--- output ---"
ls -la /tmp/bumper_smoke_vtp
