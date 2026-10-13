import pyvista as pv
import numpy as np

m = pv.read("/tmp/bumper_full_vtp/run1.vtp")
cell_keys = sorted(m.cell_data.keys())
print("n_cells:", m.n_cells)
print("cell_data fields:", cell_keys)

for key in ["cell_stress_vm_t0.000", "cell_stress_vm_t0.050", "cell_stress_vm_t0.100"]:
    arr = np.asarray(m.cell_data[key])
    print(key, "min/max/mean:", arr.min(), arr.max(), arr.mean())

for key in ["cell_effective_plastic_strain_t0.000", "cell_effective_plastic_strain_t0.050", "cell_effective_plastic_strain_t0.100"]:
    arr = np.asarray(m.cell_data[key])
    print(key, "min/max/mean:", arr.min(), arr.max(), arr.mean())

# simulate what vtp_reader.py does: cell_data_to_point_data conversion
converted = m.cell_data_to_point_data(pass_cell_data=True)
point_names = [n for n in converted.point_data.keys() if n.startswith("cell_effective_plastic_strain_") or n.startswith("cell_stress_vm_")]
print("converted point-data field count:", len(point_names))
print("sample:", point_names[:4])
