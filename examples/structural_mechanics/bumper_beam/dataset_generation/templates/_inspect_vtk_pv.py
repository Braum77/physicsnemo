import pyvista as pv
import numpy as np
from lasso.dyna import D3plot, ArrayType

vtk_path = "/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/Bumper_Beam_AP_meshedA025.vtk"
m = pv.read(vtk_path)
print("n_points:", m.n_points, "n_cells:", m.n_cells)
print("cell_data keys:", list(m.cell_data.keys()))
print("point_data keys:", list(m.point_data.keys()))

part_id = np.asarray(m.cell_data["PART_ID"])
elem_id = np.asarray(m.cell_data["ELEMENT_ID"])
print("unique part ids:", np.unique(part_id))
print("elem_id range:", elem_id.min(), elem_id.max(), "count:", len(elem_id))

vonm = np.asarray(m.cell_data["2DELEM_Von_Mises"])
eps = np.asarray(m.cell_data["2DELEM_Plastic_Strain"])
print("Von Mises nonzero count:", np.count_nonzero(vonm), "/", len(vonm))
print("Plastic strain nonzero count:", np.count_nonzero(eps), "/", len(eps))
print("Von Mises stats (nonzero):", vonm[vonm != 0].min() if np.any(vonm!=0) else None,
      vonm[vonm != 0].max() if np.any(vonm!=0) else None)

dp = D3plot("/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/d3plot")
shell_ids = dp.arrays[ArrayType.element_shell_ids]
print("d3plot shell_ids count:", len(shell_ids), "range:", shell_ids.min(), shell_ids.max())
beam_ids = dp.arrays[ArrayType.element_beam_ids]
print("d3plot beam_ids count:", len(beam_ids), "range:", beam_ids.min(), beam_ids.max())

# how many vtk cells have PART_ID matching shell parts vs elem_id matching shell_ids
shell_id_set = set(shell_ids.tolist())
is_shell_by_id = np.array([e in shell_id_set for e in elem_id])
print("vtk cells matching a d3plot shell element id:", is_shell_by_id.sum())
