#!/bin/bash
echo "--- process check ---"
ps aux | grep -E 'python|starter_linux|engine_linux' | grep -v grep
echo "--- counts ---"
cd /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset
echo "runs with engine.log: $(ls */engine.log 2>/dev/null | wc -l)"
echo "runs with NORMAL TERMINATION: $(grep -l 'NORMAL TERMINATION' */engine.log 2>/dev/null | wc -l)"
echo "runs with d3plot conversion done: $(ls */Bumper_Beam_AP_meshed.d3plot 2>/dev/null | wc -l)"
echo "runs with FAIL in any log: $(grep -rl 'FAIL' */starter.log */engine.log 2>/dev/null | wc -l)"
echo "--- currently in-progress runs (elapsed/remaining) ---"
for d in run*/; do
  d="${d%/}"
  f="$d/engine.log"
  if [ -f "$f" ] && ! grep -q 'NORMAL TERMINATION' "$f" 2>/dev/null; then
    echo "$d: $(tail -1 "$f")"
  fi
done
