#!/bin/bash
grep -n -i -E 'SCALARS|VONM|EPSP|CELL_DATA|POINT_DATA|LOOKUP_TABLE' \
  /mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/Bumper_Beam_AP_meshedA025.vtk
