#!/bin/bash
echo "--- killing current batch ---"
pkill -9 -f engine_linux64_gf 2>&1
pkill -9 -f starter_linux64_gf 2>&1
pkill -9 -f run_simulations.py 2>&1
sleep 2
pkill -9 -f engine_linux64_gf 2>&1
pkill -9 -f starter_linux64_gf 2>&1
pkill -9 -f run_simulations.py 2>&1
echo "--- remaining processes ---"
ps aux | grep -E 'python|starter_linux|engine_linux' | grep -v grep
echo "--- resetting run folders to pristine ---"
cd /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset
for d in run*/; do
  d="${d%/}"
  find "$d" -type f \
    ! -name 'Bumper_Beam_AP_meshed_0000.rad' \
    ! -name 'Bumper_Beam_AP_meshed_0001.rad' \
    ! -name "${d}.json" \
    -delete
done
echo "--- verification (should all be 3) ---"
for d in run*/; do
  n=$(ls "$d" | wc -l)
  if [ "$n" != "3" ]; then echo "MISMATCH: $d has $n files"; fi
done
echo "reset check complete"
