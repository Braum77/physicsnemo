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
Cable shapes of some runs (run*/cable.npz) at several times: side view (x-z) and top view
(x-y), with the cross-section y axis drawn every 10 nodes to show the twist.

Usage:
    python plot_shapes.py --dataset ../pilot --out ../figures/pilot_shapes.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset_generation"))
from th_io import quat_rotate  # noqa: E402

TIMES = [500, 1250, 2000, 2750, 3500, 4000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_runs", type=int, default=4)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dataset, "run*", "cable.npz")),
                   key=lambda p: int(os.path.basename(os.path.dirname(p))[3:]))[: args.max_runs]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(len(files), 2, figsize=(13, 3.6 * len(files)), squeeze=False)
    for row, f in zip(axes, files):
        d = np.load(f)
        meta = json.loads(str(d["params"]))
        p = meta["params"]
        t, pos, quat = d["time"], d["pos"], d["quat"]
        for k, tm in enumerate(TIMES):
            i = int(np.argmin(np.abs(t - tm)))
            c = cmap(k / (len(TIMES) - 1))
            ey = quat_rotate(quat[i], np.array([0.0, 1.0, 0.0])) * 0.04 * p["length"]
            for ax, (a, b) in zip(row, [(0, 2), (0, 1)]):
                ax.plot(pos[i, :, a], pos[i, :, b], color=c, lw=1.6, label=f"{t[i]:.0f} ms")
                for n in range(0, pos.shape[1], 10):
                    ax.plot([pos[i, n, a], pos[i, n, a] + ey[n, a]], [pos[i, n, b], pos[i, n, b] + ey[n, b]],
                            color=c, lw=0.8)
                ax.plot(pos[i, -1, a], pos[i, -1, b], "o", color=c, ms=4)
        name = os.path.basename(os.path.dirname(f))
        title = (f"{name}: L {p['length']:.0f} mm, EI_y {p['ei_y']:.1f}, EI_z/EI_y {p['ei_ratio']:.2f}, "
                 f"GJ/EI_y {p['gj_ratio']:.2f}, {p['mass_g_per_m']:.0f} g/m, zeta {100 * p['zeta']:.1f}%")
        for ax, (lab_a, lab_b) in zip(row, [("x", "z"), ("x", "y")]):
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.set_xlabel(f"{lab_a} (mm)")
            ax.set_ylabel(f"{lab_b} (mm)")
        row[0].set_title(title + "  | side view", fontsize=9, loc="left")
        row[1].set_title("top view (ticks: cross-section y axis every 10 nodes)", fontsize=9, loc="left")
        row[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
