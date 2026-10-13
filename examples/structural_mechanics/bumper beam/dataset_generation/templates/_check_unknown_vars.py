import numpy as np
from lasso.dyna import D3plot, ArrayType

dp = D3plot("/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/d3plot")
uv = dp.arrays[ArrayType.element_shell_unknown_variables]  # [T, N, 2]
print("shape:", uv.shape)
for t in [0, 10, 25, 50]:
    col0 = uv[t, :, 0]
    col1 = uv[t, :, 1]
    print(f"t={t}: col0 min/max/mean = {col0.min():.4f}/{col0.max():.4f}/{col0.mean():.4f} | "
          f"col1 min/max/mean = {col1.min():.4f}/{col1.max():.4f}/{col1.mean():.4f}")
