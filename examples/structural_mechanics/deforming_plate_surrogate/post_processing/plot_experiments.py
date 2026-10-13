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
Summary of the GeoTransolver experiments in experiments/TRAINING_PLAN.md, one bar
chart per quantity (mean relative L2 error, plate nodes, final-epoch checkpoints):

    experiments/experiments_disp.png
    experiments/experiments_stress.png

Solid bars = validation (used to choose), hatched = test (reported only). The dashed
line is the baseline's validation error. Reads experiments/<id>/[epoch_60/]summary_geotransolver.json.

Usage:
    python plot_experiments.py
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "experiments")
# (label, summary file relative to experiments/), all evaluated at the final epoch
RUNS = [
    ("baseline", "baseline/summary_geotransolver.json"),
    ("G2\n1,200 runs", "G2/epoch_60/summary_geotransolver.json"),
    ("G3\ndistances", "G3/epoch_60/summary_geotransolver.json"),
    ("G4\nstroke scale", "G4/epoch_60/summary_geotransolver.json"),
    ("G5\nhard BC", "G5/epoch_60/summary_geotransolver.json"),
    ("G6\ny-mirror", "G6/summary_geotransolver.json"),
    ("G7\nregularize", "G7/summary_geotransolver.json"),
    ("F1\nG2+G3+G4+G5", "F1/summary_geotransolver.json"),
    ("F1b (final)\nF1+G7", "F1b/summary_geotransolver.json"),
]
FIELDS = {"disp": "Displacement error (%)", "stress_vm": "von Mises stress error (%)"}
VAL, TEST = "#2a78d6", "#86b6ef"  # categorical slot 1 and a lighter step of the same hue (+ hatch)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main() -> None:
    data = [(label, json.load(open(os.path.join(EXP, path)))["splits"]) for label, path in RUNS]
    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "axes.edgecolor": GRID,
                         "xtick.color": INK_2, "ytick.color": INK_2, "hatch.color": SURFACE, "hatch.linewidth": 1.2})
    for key, title in FIELDS.items():
        val = [s["val"][key]["mean"] for _, s in data]
        test = [s["test"][key]["mean"] for _, s in data]
        x = np.arange(len(data))
        w = 0.38
        fig, ax = plt.subplots(figsize=(13, 5.2), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        ax.bar(x - w / 2 - 0.01, val, w, color=VAL, label="validation (used to choose)", zorder=3)
        ax.bar(x + w / 2 + 0.01, test, w, color=TEST, hatch="///", label="test (reported only)", zorder=3, linewidth=0)
        for xv, v in zip(x - w / 2 - 0.01, val):
            ax.text(xv, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color=INK, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))  # keep labels readable over the baseline line
        for xv, v in zip(x + w / 2 + 0.01, test):
            ax.text(xv, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color=INK_2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
        ax.axhline(val[0], color=INK_2, linewidth=1, linestyle="--", zorder=2)
        ax.text(len(data) - 0.5, val[0] + 0.4, "baseline (val)", ha="right", va="bottom", fontsize=10, color=INK_2)
        ax.axvspan(len(data) - 1.5, len(data) - 0.5, color="#f0efec", zorder=0)  # final model
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in data], fontsize=10.5)
        ax.set_xlim(-0.6, len(data) - 0.4)
        ax.set_ylim(0, max(val + test) * 1.15)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=14, color=INK, loc="left", pad=30)
        ax.text(0, 1.02, "GeoTransolver experiments, deforming plate. Mean relative L2 error over the runs, plate nodes, "
                "final-epoch checkpoints. Lower is better.", transform=ax.transAxes, fontsize=10, color=INK_2)
        ax.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=2, bbox_to_anchor=(0, -0.16))
        fig.tight_layout()
        out = os.path.join(EXP, f"experiments_{'disp' if key == 'disp' else 'stress'}.png")
        fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
