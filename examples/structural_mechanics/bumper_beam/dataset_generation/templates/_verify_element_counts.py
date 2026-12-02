import glob
import pyvista as pv
from lasso.dyna import D3plot, ArrayType

DATASET = "/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset"
VTP_DIR = "/tmp/bumper_full_vtp"

mismatches = []
run_dirs = sorted(glob.glob(f"{DATASET}/run*/"))
print("total runs:", len(run_dirs))

for i, run_dir in enumerate(run_dirs):
    run_name = run_dir.rstrip("/").split("/")[-1]
    d3plot_path = f"{run_dir}/d3plot"
    vtp_path = f"{VTP_DIR}/{run_name}.vtp"
    try:
        dp = D3plot(d3plot_path)
        n_shell_raw = len(dp.arrays[ArrayType.element_shell_ids])
        vtp = pv.read(vtp_path)
        n_cells_vtp = vtp.n_cells
        if n_shell_raw != n_cells_vtp:
            mismatches.append((run_name, n_shell_raw, n_cells_vtp))
    except Exception as e:
        mismatches.append((run_name, "ERROR", str(e)))
    if (i + 1) % 20 == 0:
        print(f"checked {i+1}/{len(run_dirs)}")

print("mismatches:", len(mismatches))
for m in mismatches[:20]:
    print(m)
