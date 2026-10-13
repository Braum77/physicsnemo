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
Extra data for the experiments in experiments/TRAINING_PLAN.md (the baseline data is untouched,
except for added point-data arrays it does not use).

    --extra_train   G2: convert train.tfrecord records 1000..1199 into
                    data_full/vtk/train_extra/run1201..run1400.vtp, add them to
                    global_features.json / runs.json (split "train_extra"), and build
                    data_full/vtk/train1200/ = hard links to train/ + train_extra/.
    --distances     G3: add point-data arrays dist_handle and dist_obstacle (distance of
                    every node to the nearest clamped / actuator node at t0, in m) to
                    every VTP in data_full/vtk/.
    --mirror        G6: data_full/vtk/train_mirror/ = hard links to train/ plus a copy of
                    every training run mirrored in y (y -> -y for the coordinates, the
                    displacements and the actuator stroke), named run<N+10000>.

Usage:
    python make_experiment_data.py --extra_train
    python make_experiment_data.py --distances
    python make_experiment_data.py --mirror
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pyvista as pv

from convert_to_vtp import write_run
from tfrecord_io import iter_trajectories

HERE = os.path.dirname(os.path.abspath(__file__))
VTK = os.path.join(HERE, "..", "data_full", "vtk")
GF_PATH = os.path.join(HERE, "global_features.json")
RUNS_PATH = os.path.join(HERE, "runs.json")
MIRROR_OFFSET = 10000


def link_all(src_dir: str, dst_dir: str) -> int:
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(src_dir, "*.vtp")):
        dst = os.path.join(dst_dir, os.path.basename(f))
        if not os.path.exists(dst):
            os.link(f, dst)  # hard link: no extra disk space
        n += 1
    return n


def extra_train(first: int = 1000, count: int = 200, first_run: int = 1201) -> None:
    gf, info = json.load(open(GF_PATH)), json.load(open(RUNS_PATH))
    out_dir = os.path.join(VTK, "train_extra")
    os.makedirs(out_dir, exist_ok=True)
    meta = os.path.join(HERE, "raw", "meta.json")
    n = 0
    for idx, traj in enumerate(iter_trajectories(os.path.join(HERE, "raw", "train.tfrecord"), meta, limit=first + count)):
        if idx < first:
            continue
        name = f"run{first_run + n}"
        r = write_run(traj, os.path.join(out_dir, f"{name}.vtp"))
        gf[name] = {f"actuator_stroke_{a}_cm": round(v * 100, 5) for a, v in zip("xyz", r["stroke_m"])}
        info["runs"][name] = {"split": "train_extra", "tfrecord": "train.tfrecord", "record_index": idx,
                              "turn_step": r["turn_step"], "n_nodes": r["n_nodes"], "n_tets": r["n_tets"]}
        n += 1
    json.dump(gf, open(GF_PATH, "w"), indent=1)
    json.dump(info, open(RUNS_PATH, "w"), indent=1)
    total = link_all(os.path.join(VTK, "train"), os.path.join(VTK, "train1200")) + \
        link_all(out_dir, os.path.join(VTK, "train1200"))
    print(f"train_extra: {n} runs; train1200: {total} runs")


def nearest_distance(points: np.ndarray, targets: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        d = points[i:i + chunk, None, :] - targets[None, :, :]
        out[i:i + chunk] = np.sqrt(np.einsum("ijk,ijk->ij", d, d).min(1))
    return out


def distances() -> None:
    files = sorted(glob.glob(os.path.join(VTK, "*", "run*.vtp")))
    done = set()
    for f in files:
        key = os.stat(f).st_ino  # hard links point to the same file: process once
        if key in done:
            continue
        done.add(key)
        m = pv.read(f)
        p = np.asarray(m.points)
        nt = np.asarray(m.point_data["node_type"])
        m.point_data["dist_handle"] = nearest_distance(p, p[nt == 3]).astype(np.float32)
        m.point_data["dist_obstacle"] = nearest_distance(p, p[nt == 1]).astype(np.float32)
        m.save(f, binary=True)
    print(f"distances added to {len(done)} VTP files")


def mirror() -> None:
    gf, info = json.load(open(GF_PATH)), json.load(open(RUNS_PATH))
    dst = os.path.join(VTK, "train_mirror")
    n_orig = link_all(os.path.join(VTK, "train"), dst)
    n = 0
    for f in glob.glob(os.path.join(VTK, "train", "run*.vtp")):
        run = os.path.splitext(os.path.basename(f))[0]
        name = f"run{int(run[3:]) + MIRROR_OFFSET}"
        m = pv.read(f)
        pts = np.asarray(m.points).copy()
        pts[:, 1] *= -1
        m.points = pts
        for k in list(m.point_data.keys()):
            if k.startswith("displacement_t"):
                d = np.asarray(m.point_data[k]).copy()
                d[:, 1] *= -1
                m.point_data[k] = d
        # mirroring the tetra connectivity flips the orientation; the faces are only used
        # for graph edges and rendering, so the cell order does not need to be fixed
        m.save(os.path.join(dst, f"{name}.vtp"), binary=True)
        g = dict(gf[run])
        g["actuator_stroke_y_cm"] = -g["actuator_stroke_y_cm"]
        gf[name] = g
        info["runs"][name] = dict(info["runs"][run], split="train_mirror", mirror_of=run)
        n += 1
    json.dump(gf, open(GF_PATH, "w"), indent=1)
    json.dump(info, open(RUNS_PATH, "w"), indent=1)
    print(f"train_mirror: {n_orig} original + {n} mirrored runs")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--extra_train", action="store_true")
    p.add_argument("--distances", action="store_true")
    p.add_argument("--mirror", action="store_true")
    args = p.parse_args()
    if args.extra_train:
        extra_train()
    if args.distances:
        distances()
    if args.mirror:
        mirror()


if __name__ == "__main__":
    main()
