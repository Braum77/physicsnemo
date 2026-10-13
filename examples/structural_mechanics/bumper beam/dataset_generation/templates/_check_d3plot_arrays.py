from lasso.dyna import D3plot, ArrayType

dp = D3plot("/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/d3plot")

print("=== all available arrays ===")
for k in sorted(dp.arrays.keys()):
    arr = dp.arrays[k]
    print(k, getattr(arr, "shape", type(arr)))

print()
print("=== stress/strain related ArrayType constants ===")
for name in dir(ArrayType):
    if not name.startswith("_") and ("stress" in name.lower() or "strain" in name.lower() or "plastic" in name.lower()):
        print(name, "=", getattr(ArrayType, name))
