import pyvista as pv
import numpy as np
from lasso.dyna import D3plot, ArrayType

vtk_path = "/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/Bumper_Beam_AP_meshedA025.vtk"
m = pv.read(vtk_path)
ctypes = np.asarray(m.celltypes)
elem_id = np.asarray(m.cell_data["ELEMENT_ID"])
vonm = np.asarray(m.cell_data["2DELEM_Von_Mises"])
is_2d = np.isin(ctypes, [5, 9])

dp = D3plot("/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/d3plot")
shell_ids = dp.arrays[ArrayType.element_shell_ids]
shell_id_set = set(shell_ids.tolist())

cand = np.where(is_2d & np.isin(elem_id, list(shell_id_set)))[0]
print("candidate 2D cells with shell-range id:", len(cand))

cand_ids = elem_id[cand]
uniq, counts = np.unique(cand_ids, return_counts=True)
dup_ids = uniq[counts > 1]
print("unique ids among candidates:", len(uniq), "dup ids:", len(dup_ids))

if len(dup_ids) > 0:
    print("example dup id:", dup_ids[0], "cell indices:", cand[cand_ids == dup_ids[0]])
    for ci in cand[cand_ids == dup_ids[0]]:
        print("  cell", ci, "vonm=", vonm[ci], "celltype=", ctypes[ci], "part=", m.cell_data["PART_ID"][ci])

# Build id -> first-occurrence cell index map, then check it covers exactly shell_ids 1..13626
id_to_cell = {}
for ci in cand:
    cid = elem_id[ci]
    if cid not in id_to_cell:
        id_to_cell[cid] = ci

print("mapped ids:", len(id_to_cell), "expected:", len(shell_id_set))
missing = shell_id_set - set(id_to_cell.keys())
print("missing shell ids:", len(missing), list(missing)[:10])
