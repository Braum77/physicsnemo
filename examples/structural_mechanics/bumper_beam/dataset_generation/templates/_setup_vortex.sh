#!/bin/bash
set -e
export HOME=/root
source /opt/radioss_venv/bin/activate
pip install -q lasso-python
echo LASSO_OK
cd /tmp
rm -rf Vortex-Radioss
git clone -q https://github.com/Vortex-CAE/Vortex-Radioss.git
cd Vortex-Radioss
pip install -q -e .
python -c "from vortex_radioss.animtod3plot.Anim_to_D3plot import readAndConvert; print('IMPORT_OK')"
