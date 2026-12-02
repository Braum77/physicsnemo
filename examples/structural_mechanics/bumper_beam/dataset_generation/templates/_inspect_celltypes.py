import pyvista as pv
import numpy as np

vtk_path = "/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/Bumper_Beam_AP_meshedA025.vtk"
m = pv.read(vtk_path)
ctypes = np.asarray(m.celltypes)
vals, counts = np.unique(ctypes, return_counts=True)
for v, c in zip(vals, counts):
    print("celltype", v, "count", c)

elem_id = np.asarray(m.cell_data["ELEMENT_ID"])
vonm = np.asarray(m.cell_data["2DELEM_Von_Mises"])

# VTK_TRIANGLE=5, VTK_QUAD=9
is_2d = np.isin(ctypes, [5, 9])
print("2D (tri/quad) cell count:", is_2d.sum())
print("Von Mises nonzero AND is_2d match:", np.array_equal(is_2d, vonm != 0))
print("elem_id for 2D cells - min/max/unique count:", elem_id[is_2d].min(), elem_id[is_2d].max(), len(np.unique(elem_id[is_2d])))
print("first 10 2D elem_ids:", elem_id[is_2d][:10])
print("is elem_id for 2D cells sorted ascending?", np.all(np.diff(elem_id[is_2d]) >= 0))
