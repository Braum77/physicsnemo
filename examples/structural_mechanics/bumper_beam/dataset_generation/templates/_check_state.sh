#!/bin/bash
BASE=/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam
echo "--- dataset_done (completed) count ---"
ls -d "$BASE/dataset_done"/run*/ 2>/dev/null | wc -l
echo "--- dataset (remaining) count ---"
ls -d "$BASE/dataset"/run*/ 2>/dev/null | wc -l
echo "--- sample dataset/run2 contents (should be pristine, 3 files) ---"
ls "$BASE/dataset/run2/" 2>/dev/null
echo "--- global_features.json exists? ---"
ls -la "$BASE/global_features.json" 2>/dev/null
