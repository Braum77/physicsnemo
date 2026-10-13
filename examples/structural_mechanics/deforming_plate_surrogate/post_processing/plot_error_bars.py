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
Grouped bar charts of the relative L2 error (%), one image per physical quantity:

    <out_dir>/error_bars_disp.png      displacement (plate nodes)
    <out_dir>/error_bars_stress.png    von Mises stress (plate nodes)

Five series: the final GeoTransolver (experiments/F1b, 1,200 training runs), and
GeoTransolver and MeshGraphNet each trained on 1,000 runs (baseline, this folder)
and on 100 runs (archive_small_100/). Groups: train / val / test as
defined in each experiment (different numbers of runs), plus "test: same 20 runs",
the 20 test records both experiments share (the small run's test set; mapped to
the full run through the tfrecord record index in runs.json). Bar = mean over the
runs of a group, dot = median.

ux / uy / uz are left out on purpose: the components a run does not push along
have near-zero true values, so their percentages are huge and not informative.

Usage:
    python plot_error_bars.py
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, ".."))
ARCHIVE = os.path.join(PROJECT, "archive_small_100")
# hue = model (categorical slots 1, 2); lighter step + hatch = 100 training runs
SERIES = [
    ("geotransolver_final", "full", "GeoTransolver final (F1b), 1200 runs", "#1baf7a", None),  # slot 3
    ("geotransolver", "full", "GeoTransolver, 1000 runs", "#2a78d6", None),
    ("geotransolver", "small", "GeoTransolver, 100 runs", "#86b6ef", "///"),
    ("mgn", "full", "MeshGraphNet, 1000 runs", "#eb6834", None),
    ("mgn", "small", "MeshGraphNet, 100 runs", "#f4a98b", "///"),
]
FIELDS = {"disp": ("disp_error_pct", "Displacement error (%)"),
          "stress": ("stress_vm_error_pct", "von Mises stress error (%)")}
GROUPS = ["train", "val", "test", "shared"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load_runs(compare_dir: str, tag: str) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(compare_dir, f"metrics_{tag}.csv"))
    return m[m.run != "mean"].set_index("run")


def shared_runs() -> tuple[list[str], list[str]]:
    """Names of the shared test records in the small and in the full experiment."""
    small = json.load(open(os.path.join(ARCHIVE, "dataset_generation", "runs.json")))["runs"]
    full = json.load(open(os.path.join(PROJECT, "dataset_generation", "runs.json")))["runs"]
    by_rec = {(v["tfrecord"], v["record_index"]): r for r, v in full.items()}
    small_test = sorted([r for r, v in small.items() if v["split"] == "test"], key=lambda r: int(r[3:]))
    return small_test, [by_rec[(small[r]["tfrecord"], small[r]["record_index"])] for r in small_test]


def group_values(df: pd.DataFrame, col: str, group: str, shared: list[str]) -> pd.Series:
    return df.loc[shared, col] if group == "shared" else df[df.split == group][col]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=os.path.join(PROJECT, "data_full", "compare_vtu"))
    args = p.parse_args()

    data = {(tag, exp): load_runs(os.path.join(PROJECT if exp == "full" else ARCHIVE, "data_full", "compare_vtu"), tag)
            for tag, exp, *_ in SERIES}
    shared_small, shared_full = shared_runs()
    n = {exp: {g: int((data[("geotransolver", exp)].split == g).sum()) for g in ("train", "val", "test")} for exp in ("full", "small")}
    labels = [f"train\n({n['full']['train']} / {n['small']['train']} runs)",
              f"val\n({n['full']['val']} / {n['small']['val']} runs)",
              f"test\n({n['full']['test']} / {n['small']['test']} runs)",
              f"test: same {len(shared_full)} runs\n(both experiments)"]

    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "hatch.color": SURFACE, "hatch.linewidth": 1.2})
    os.makedirs(args.out_dir, exist_ok=True)
    for key, (col, title) in FIELDS.items():
        fig, ax = plt.subplots(figsize=(12, 5.2), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        x = np.arange(len(GROUPS))
        width = 0.15
        top = 0
        for i, (tag, exp, name, color, hatch) in enumerate(SERIES):
            shared = shared_full if exp == "full" else shared_small
            vals = [group_values(data[(tag, exp)], col, g, shared) for g in GROUPS]
            means = [v.mean() for v in vals]
            medians = [v.median() for v in vals]
            xs = x + (i - (len(SERIES) - 1) / 2) * (width + 0.012)  # small surface gap between adjacent bars
            ax.bar(xs, means, width=width, color=color, hatch=hatch, label=name, zorder=3, linewidth=0)
            ax.scatter(xs, medians, s=20, color=SURFACE, edgecolor=INK, linewidth=1.0, zorder=4,
                       label="median" if i == 0 else None)
            for xv, v in zip(xs, means):
                ax.text(xv, v + 1.0, f"{v:.0f}" if v >= 100 else f"{v:.1f}", ha="center", va="bottom",
                        fontsize=10, color=INK, zorder=5)  # Calibri < 10 pt does not render here
            top = max(top, max(means), max(medians))
        ax.axvspan(2.5, 3.5, color="#f0efec", zorder=0)  # highlight the strictly comparable group
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10.5)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(0, top * 1.12)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=14, color=INK, loc="left", pad=34)
        ax.text(0, 1.02, "Deforming plate, plate nodes. Bar = mean, dot = median. Run counts: 1000-run / 100-run experiment.",
                transform=ax.transAxes, fontsize=10, color=INK_2)
        handles, names = ax.get_legend_handles_labels()
        order = [names.index(s[2]) for s in SERIES] + [names.index("median")]
        ax.legend([handles[k] for k in order], [names[k] for k in order], frameon=False, fontsize=10.5,
                  loc="upper left", ncol=3, bbox_to_anchor=(0, -0.2))
        fig.tight_layout()
        out = os.path.join(args.out_dir, f"error_bars_{key}.png")
        fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
