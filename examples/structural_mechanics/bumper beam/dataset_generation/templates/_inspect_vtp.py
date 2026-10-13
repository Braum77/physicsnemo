import pyvista as pv

m = pv.read("/tmp/bumper_smoke_vtp/run1.vtp")
print("n_points:", m.n_points)
print("n_cells:", m.n_cells)
names = sorted(m.point_data.keys())
disp_names = [n for n in names if n.startswith("displacement_t")]
other_names = [n for n in names if not n.startswith("displacement_t")]
print("num displacement fields:", len(disp_names))
print("first/last displacement fields:", disp_names[:2], disp_names[-2:])
print("other point_data fields:", other_names)
import numpy as np
d0 = m.point_data[disp_names[0]]
dlast = m.point_data[disp_names[-1]]
print("disp t0 max abs:", float(np.max(np.abs(d0))))
print("disp tlast max abs:", float(np.max(np.abs(dlast))))
