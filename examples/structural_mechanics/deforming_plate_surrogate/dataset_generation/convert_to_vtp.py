# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Convert DeepMind deforming_plate tfrecords (COMSOL, 400 steps, tetrahedral
meshes) into one VTP per run, in the same format the bumper beam pipeline
(vtp_reader.Reader + datapipe) reads:

    data_full/vtk/{train,val,test}/runN.vtp
    dataset_generation/global_features.json     per-run global inputs (numeric only)
    dataset_generation/runs.json                run -> split, tfrecord index, steps

Per VTP:
    points        mesh_pos (t0 coordinates, m)
    faces         the 4 triangles of every tetrahedron (so graph edges = all tet edges)
    field data    tetra [C, 4] (true cell connectivity, used for VTU export), steps [51]
    point data    displacement_t<label>  [N, 3] relative to t0 (m)
                  stress_vm_t<label>     [N]    von Mises stress (MPa)
                  is_obstacle, is_handle [N]    node-type flags (static features)
                  node_type              [N]    0 normal, 1 obstacle (actuator), 3 handle (fixed)

51 of the 400 steps are kept (np.linspace(0, 399, 51) rounded). The time label is
step / 1000 ("pseudo-time"; the dataset has no physical dt): t0.000 ... t0.399.

Global features: actuator_stroke_x/y/z_cm = travel vector of the actuator
(centroid of the obstacle nodes) at its turning point, in cm. The actuator moves
in a straight line (along x, y or z depending on the run) at constant speed,
turns around near step 360, and retracts by step 399.

Input: raw/{train,valid,test}.tfrecord (full download) or, if a full file is not
there, raw/{split}_part.tfrecord (partial download, see tfrecord_io.py).

Usage:
    python convert_to_vtp.py                                     # 1000 / 100 / 100 (train.tfrecord holds 1200)
    python convert_to_vtp.py --n_train 100 --n_val 5 --n_test 20 # small subset
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pyvista as pv

from tfrecord_io import iter_trajectories

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_VTK = os.path.join(HERE, "..", "data_full", "vtk")
N_FRAMES = 51
TET_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def write_run(traj: dict, path: str) -> dict:
    mesh_pos = traj["mesh_pos"][0].astype(np.float64)
    tets = traj["cells"][0].astype(np.int64)
    node_type = traj["node_type"][0, :, 0].astype(np.int32)
    world_pos = traj["world_pos"].astype(np.float64)
    stress = traj["stress"][..., 0].astype(np.float64) / 1e6  # Pa -> MPa

    tris = tets[:, TET_FACES].reshape(-1, 3)
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    poly = pv.PolyData(mesh_pos, faces=faces)

    steps = np.round(np.linspace(0, world_pos.shape[0] - 1, N_FRAMES)).astype(int)
    for s in steps:
        label = f"t{s / 1000:.3f}"
        poly.point_data[f"displacement_{label}"] = world_pos[s] - mesh_pos
        poly.point_data[f"stress_vm_{label}"] = stress[s]
    poly.point_data["node_type"] = node_type
    poly.point_data["is_obstacle"] = (node_type == 1).astype(np.float32)
    poly.point_data["is_handle"] = (node_type == 3).astype(np.float32)
    poly.field_data["tetra"] = tets
    poly.field_data["steps"] = steps
    poly.save(path, binary=True)

    obs = node_type == 1
    d = world_pos[:, obs].mean(1) - mesh_pos[obs].mean(0)  # actuator centroid travel [T, 3]
    turn = int(np.linalg.norm(d, axis=1).argmax())
    return {"stroke_m": d[turn].tolist(), "turn_step": turn, "n_nodes": int(len(mesh_pos)),
            "n_tets": int(len(tets)), "steps": steps.tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default=os.path.join(HERE, "raw"))
    p.add_argument("--n_train", type=int, default=1000)
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--n_test", type=int, default=100)
    args = p.parse_args()

    meta = os.path.join(args.raw_dir, "meta.json")
    gf, runs = {}, {}
    run_id = 0
    for split, src, n in [("train", "train", args.n_train), ("val", "valid", args.n_val),
                          ("test", "test", args.n_test)]:
        out_dir = os.path.join(OUT_VTK, split)
        os.makedirs(out_dir, exist_ok=True)
        count = 0
        tf_path = os.path.join(args.raw_dir, f"{src}.tfrecord")
        if not os.path.exists(tf_path):
            tf_path = os.path.join(args.raw_dir, f"{src}_part.tfrecord")
        for idx, traj in enumerate(iter_trajectories(tf_path, meta, limit=n)):
            run_id += 1
            name = f"run{run_id}"
            info = write_run(traj, os.path.join(out_dir, f"{name}.vtp"))
            gf[name] = {f"actuator_stroke_{a}_cm": round(v * 100, 5) for a, v in zip("xyz", info["stroke_m"])}
            runs[name] = {"split": split, "tfrecord": f"{src}.tfrecord", "record_index": idx,
                          "turn_step": info["turn_step"], "n_nodes": info["n_nodes"], "n_tets": info["n_tets"]}
            count += 1
        if count < n:
            raise SystemExit(f"only {count} complete records in {tf_path} (need {n})")
        print(f"{split}: {count} runs -> {out_dir}")

    json.dump(gf, open(os.path.join(HERE, "global_features.json"), "w"), indent=1)
    json.dump({"frames": N_FRAMES, "steps": info["steps"], "runs": runs},
              open(os.path.join(HERE, "runs.json"), "w"), indent=1)
    turns = sorted({r["turn_step"] for r in runs.values()})
    axes = [ "xyz"[int(np.argmax(np.abs(list(v.values()))))] for v in gf.values()]
    mags = [float(np.linalg.norm(list(v.values()))) for v in gf.values()]
    print(f"actuator turn step(s): {turns}; stroke |d| {min(mags):.2f} .. {max(mags):.2f} cm; "
          f"axis counts x/y/z: {axes.count('x')}/{axes.count('y')}/{axes.count('z')}")


if __name__ == "__main__":
    main()
