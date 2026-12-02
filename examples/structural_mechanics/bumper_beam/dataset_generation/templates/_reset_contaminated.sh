#!/bin/bash
set -e
DATASET=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset
cd "$DATASET"

echo "--- runs with ANY simulation output (to inspect) ---"
for d in run*/; do
  d="${d%/}"
  if ls "$d"/*.log >/dev/null 2>&1 || ls "$d"/Bumper_Beam_AP_meshedA0* >/dev/null 2>&1; then
    echo "$d has output"
  fi
done

echo "--- resetting ALL run folders to pristine (keep only _0000.rad, _0001.rad, run*.json) ---"
for d in run*/; do
  d="${d%/}"
  find "$d" -type f \
    ! -name 'Bumper_Beam_AP_meshed_0000.rad' \
    ! -name 'Bumper_Beam_AP_meshed_0001.rad' \
    ! -name "${d}.json" \
    -delete
done

echo "--- verification: file count per run should be 3 ---"
for d in run1 run2 run10 run100 run101 run102 run103 run135; do
  echo "$d: $(ls "$d" | wc -l) files -> $(ls "$d" | tr '\n' ' ')"
done
