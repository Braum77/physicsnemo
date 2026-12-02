#!/bin/bash
set -e
export HOME=/root
export OPENRADIOSS_PATH=/mnt/c/code/2-cae/OpenRadioss
export RAD_H3D_PATH=$OPENRADIOSS_PATH/extlib/h3d/lib/linux64
export LD_LIBRARY_PATH=$RAD_H3D_PATH:$OPENRADIOSS_PATH/extlib/hm_reader/linux64:$LD_LIBRARY_PATH
source /opt/radioss_venv/bin/activate

TEST_DIR=/tmp/bumper_smoke
cd "$TEST_DIR"

echo "--- anim_to_vtk ---"
for f in Bumper_Beam_AP_meshedA0*; do
  "$OPENRADIOSS_PATH/exec/anim_to_vtk_linux64_gf" "$f" > "${f}.vtk.log" 2>&1
done
ls *.vtk 2>/dev/null | wc -l

echo "--- Anim_to_D3plot ---"
python -c "
from vortex_radioss.animtod3plot.Anim_to_D3plot import readAndConvert
readAndConvert('$TEST_DIR/Bumper_Beam_AP_meshed')
"
echo "--- d3plot files ---"
ls -la Bumper_Beam_AP_meshed.d3plot*
