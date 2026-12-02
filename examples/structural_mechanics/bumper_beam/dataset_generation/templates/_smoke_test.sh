#!/bin/bash
set -e
export HOME=/root
export OPENRADIOSS_PATH=/mnt/c/code/2-cae/OpenRadioss
export RAD_CFG_PATH=$OPENRADIOSS_PATH/hm_cfg_files
export RAD_H3D_PATH=$OPENRADIOSS_PATH/extlib/h3d/lib/linux64
export OMP_STACKSIZE=400m
export OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=$RAD_H3D_PATH:$OPENRADIOSS_PATH/extlib/hm_reader/linux64:$LD_LIBRARY_PATH

TEST_DIR=/tmp/bumper_smoke
rm -rf "$TEST_DIR"
mkdir -p "$TEST_DIR"
cp /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/templates/Bumper_Beam_AP_meshed_0000.rad "$TEST_DIR/"
cp /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/templates/Bumper_Beam_AP_meshed_0001.rad "$TEST_DIR/"
cd "$TEST_DIR"

echo "--- STARTER ---"
"$OPENRADIOSS_PATH/exec/starter_linux64_gf" -i Bumper_Beam_AP_meshed_0000.rad -nt $OMP_NUM_THREADS
echo "STARTER_EXIT=$?"

echo "--- ENGINE ---"
"$OPENRADIOSS_PATH/exec/engine_linux64_gf" -i Bumper_Beam_AP_meshed_0001.rad
echo "ENGINE_EXIT=$?"

echo "--- ANIM FILES ---"
ls -la Bumper_Beam_AP_meshedA* 2>&1 || echo "NO ANIM FILES FOUND"
echo "--- T-FILE ---"
ls -la Bumper_Beam_AP_meshedT* 2>&1 || echo "NO T-FILE FOUND"
