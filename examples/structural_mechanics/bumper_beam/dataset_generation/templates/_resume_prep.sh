#!/bin/bash
set -e
DATASET=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset
DONE_DIR=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset_done
mkdir -p "$DONE_DIR"
cd "$DATASET"

echo "--- identifying fully-done runs (NORMAL TERMINATION + d3plot conversion) ---"
done_count=0
for d in run*/; do
  d="${d%/}"
  if [ -f "$d/engine.log" ] && grep -q 'NORMAL TERMINATION' "$d/engine.log" 2>/dev/null \
     && [ -f "$d/Bumper_Beam_AP_meshed.d3plot" ]; then
    mv "$d" "$DONE_DIR/$d"
    done_count=$((done_count+1))
  fi
done
echo "moved $done_count fully-done runs to $DONE_DIR"

echo "--- resetting remaining (partial/untouched) runs to pristine ---"
for d in run*/; do
  d="${d%/}"
  find "$d" -type f \
    ! -name 'Bumper_Beam_AP_meshed_0000.rad' \
    ! -name 'Bumper_Beam_AP_meshed_0001.rad' \
    ! -name "${d}.json" \
    -delete
done

echo "--- remaining run count to simulate ---"
ls -d run*/ 2>/dev/null | wc -l
echo "--- done count backed up ---"
ls -d "$DONE_DIR"/run*/ 2>/dev/null | wc -l
