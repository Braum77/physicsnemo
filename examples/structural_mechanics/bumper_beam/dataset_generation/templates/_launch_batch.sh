#!/bin/bash
export HOME=/root
export OPENRADIOSS_ROOT=/mnt/c/code/2-cae/OpenRadioss
export MAX_PARALLEL_JOBS=5
export OMP_NUM_THREADS=2
cd /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam
nohup /opt/radioss_venv/bin/python run_simulations.py > /tmp/run_simulations.log 2>&1 &
echo "LAUNCHED_PID=$!"
disown
sleep 3
echo "--- log tail ---"
tail -10 /tmp/run_simulations.log
