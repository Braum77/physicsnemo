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
Per-node True vs Predicted plot with R^2 for one split (default: test), from the
VTU files in data_full/compare_vtu/ (ground truth: comsol/, prediction:
predict_<model>/):

    displacement magnitude |u| (mm), relative to t0
    von Mises stress (MPa)

Every plate node (node_type != 1; the actuator's motion is prescribed) of every
predicted frame (001-050) of every run in the split is used; R^2 = 1 - SS_res /
SS_tot over all of them. 2D histogram with a log colour scale.

Usage:
    python plot_r2_scatter.py --model geotransolver
    python plot_r2_scatter.py --model mgn --split val
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE_DIR = os.path.join(HERE, "..", "data_full", "compare_vtu")
FIELDS = {"disp": "Displacement |u| (mm)", "stress_vm": "von Mises stress (MPa)"}
MODEL_NAMES = {"geotransolver": "GeoTransolver", "mgn": "MeshGraphNet",
               "geotransolver_final": "GeoTransolver (final, experiments/F1b)"}


def collect(compare_dir: str, model: str, split: str):
    pred_dir = os.path.join(compare_dir, f"predict_{model}", split)
    runs = sorted(os.listdir(pred_dir), key=lambda r: int(r[3:]))
    pred = {k: [] for k in FIELDS}
    true = {k: [] for k in FIELDS}
    for run in runs:
        frames = sorted(glob.glob(os.path.join(pred_dir, run, "vtu", f"{run}_*.vtu")))
        for f in frames[1:]:  # frame 000 is the undeformed input
            p = pv.read(f)
            g = pv.read(os.path.join(compare_dir, "comsol", split, run, "vtu", os.path.basename(f)))
            plate = np.asarray(g["node_type"]) != 1
            pred["disp"].append(1000 * np.linalg.norm(p["displacement"][plate], axis=1))
            true["disp"].append(1000 * np.linalg.norm(g["displacement"][plate], axis=1))
            pred["stress_vm"].append(p["stress_vm"][plate])
            true["stress_vm"].append(g["stress_vm"][plate])
    return {k: (np.concatenate(pred[k]), np.concatenate(true[k])) for k in FIELDS}, runs


def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    return float(1.0 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    p.add_argument("--compare_dir", default=COMPARE_DIR)
    p.add_argument("--split", default="test")
    p.add_argument("--output", default=None, help="Default: <compare_dir>/r2_scatter_<model>.png")
    args = p.parse_args()
    compare_dir = os.path.abspath(args.compare_dir)
    output = args.output or os.path.join(compare_dir, f"r2_scatter_{args.model}.png")

    data, runs = collect(compare_dir, args.model, args.split)
    ckpt_file = os.path.join(compare_dir, f"predict_{args.model}", "checkpoint.txt")
    ckpt = open(ckpt_file).read().strip() if os.path.exists(ckpt_file) else "unknown checkpoint"
    n = len(next(iter(data.values()))[0])

    fig, axes = plt.subplots(1, len(FIELDS), figsize=(12, 6.2))
    for ax, (k, label) in zip(axes, FIELDS.items()):
        pred, true = data[k]
        r2 = r2_score(pred, true)
        lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
        h = ax.hist2d(true, pred, bins=250, range=[[lo, hi], [lo, hi]], norm=LogNorm(), cmap="viridis")
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"True {label}"); ax.set_ylabel(f"Predicted {label}")
        ax.set_title(f"{label}\nR$^2$ = {r2:.4f}")
        fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04, label="points per bin")
        print(f"{k:<10} R2 = {r2:.4f}")
    fig.suptitle(f"{MODEL_NAMES[args.model]} — {args.split} set: per-node true vs predicted (plate nodes)\n"
                 f"{len(runs)} runs x 50 frames, {n:,} points per field; {ckpt}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))  # leave room for the two-line suptitle
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
