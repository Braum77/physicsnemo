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
Ground Truth | Prediction | Error animation for one run, read directly from the
VTU time series in data_full/compare_vtu/ (comsol/ vs predict_<model>/), so the
GeoTransolver and MeshGraphNet animations are made the same way. Rows:
displacement magnitude (mm) and von Mises stress (MPa). Only the outer surface
of the tetrahedral mesh is drawn.

Camera (the same for every run): z up, elevation 30 deg, azimuth -45 deg
(matplotlib convention; camera on the +x / -y diagonal). The clamped nodes lie on
the y_min end in almost every run, so this puts the fixed face at the front left
and the free end towards the back right. Change with --elevation / --azimuth.

Coordinates are drawn as they are (no per-run rotation). --flip_up_runs draws the
runs whose actuator pushes along +z rotated 180 deg about the x-axis, so that
they also press downwards (this makes z point down for those runs).

Usage:
    python make_compare_gif.py --model geotransolver --run run106
    python make_compare_gif.py --model mgn --split test --all
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import pyvista as pv

from make_true_pred_error_gif import COLUMN_HEADERS, render_true_pred_error_gif

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE_DIR = os.path.join(HERE, "..", "data_full", "compare_vtu")
GLOBAL_FEATURES = os.path.join(HERE, "..", "dataset_generation", "global_features.json")
MODEL_NAMES = {"geotransolver": "GeoTransolver", "mgn": "MeshGraphNet", "geotransolver_final": "GeoTransolver final"}
TET_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
ELEVATION, AZIMUTH = 30.0, -45.0  # z up; the y_min face (clamped in almost every run) at the front left


def pushes_up(run: str) -> bool:
    """True if the actuator's dominant travel is along +z."""
    v = json.load(open(GLOBAL_FEATURES))[run]
    d = [v["actuator_stroke_x_cm"], v["actuator_stroke_y_cm"], v["actuator_stroke_z_cm"]]
    return max(range(3), key=lambda i: abs(d[i])) == 2 and d[2] > 0


def surface_faces(grid: pv.UnstructuredGrid) -> np.ndarray:
    """Boundary triangles of a tetrahedral grid (faces used by exactly one tet), PyVista face array."""
    tets = grid.cells.reshape(-1, 5)[:, 1:]
    tris = np.sort(tets[:, TET_FACES].reshape(-1, 3), axis=1)
    counts = Counter(map(tuple, tris))
    boundary = np.array([t for t in map(tuple, tris) if counts[t] == 1])
    return np.hstack([np.full((len(boundary), 1), 3), boundary]).ravel()


def read_series(run_dir: str, run: str, flip: bool = False):
    frames = sorted(glob.glob(os.path.join(run_dir, "vtu", f"{run}_*.vtu")))
    grids = [pv.read(f) for f in frames]
    pos = np.stack([g.points for g in grids]) * 1000.0  # m -> mm
    if flip:  # 180 deg about x (a rotation, not a mirror)
        pos[..., 1:] *= -1
    stress = np.stack([np.asarray(g["stress_vm"]) for g in grids])
    return grids[0], pos, stress


def camera(elevation: float = ELEVATION, azimuth: float = AZIMUTH):
    """PyVista camera looking at the origin from (elevation, azimuth) in degrees, z up;
    the renderer's reset_camera() then re-centres and fits it to the mesh."""
    e, a = np.radians(elevation), np.radians(azimuth)
    direction = (np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e))
    return [direction, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]


def build(compare_dir: str, model: str, split: str, run: str, out_gif: str, fps: int = 8,
          flip: bool = False, elevation: float = ELEVATION, azimuth: float = AZIMUTH) -> None:
    g0, true_pos, true_s = read_series(os.path.join(compare_dir, "comsol", split, run), run, flip)
    _, pred_pos, pred_s = read_series(os.path.join(compare_dir, f"predict_{model}", split, run), run, flip)
    render_true_pred_error_gif(
        true_pos[0], surface_faces(g0), true_pos, pred_pos, out_gif,
        fields=("displacement", "stress_vm"),
        true_scalars={"stress_vm": true_s}, pred_scalars={"stress_vm": pred_s}, fps=fps,
        camera=camera(elevation, azimuth),
        headers=(COLUMN_HEADERS[0], f"Prediction ({MODEL_NAMES[model]})", COLUMN_HEADERS[2]),
    )
    print(f"Saved {out_gif}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    p.add_argument("--compare_dir", default=COMPARE_DIR)
    p.add_argument("--split", default="test")
    p.add_argument("--run", default=None)
    p.add_argument("--all", action="store_true", help="All runs of the split.")
    p.add_argument("--out_dir", default=os.path.join(HERE, "..", "figures", "gifs"))
    p.add_argument("--elevation", type=float, default=ELEVATION, help="Camera elevation (deg).")
    p.add_argument("--azimuth", type=float, default=AZIMUTH, help="Camera azimuth (deg), matplotlib convention.")
    p.add_argument("--flip_up_runs", action="store_true",
                   help="Rotate runs pushed along +z by 180 deg about x, so they press downwards.")
    args = p.parse_args()
    compare_dir = os.path.abspath(args.compare_dir)
    runs = (sorted(os.listdir(os.path.join(compare_dir, f"predict_{args.model}", args.split)), key=lambda r: int(r[3:]))
            if args.all else [args.run])
    os.makedirs(args.out_dir, exist_ok=True)
    for run in runs:
        build(compare_dir, args.model, args.split, run,
              os.path.join(args.out_dir, f"{run}_{args.model}_true_pred_error.gif"),
              flip=args.flip_up_runs and pushes_up(run), elevation=args.elevation, azimuth=args.azimuth)


if __name__ == "__main__":
    main()
