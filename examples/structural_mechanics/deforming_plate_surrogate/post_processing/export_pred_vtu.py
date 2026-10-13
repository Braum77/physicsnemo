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
Run a trained one-shot model (GeoTransolver or MeshGraphNet) on every run in
data_full/vtk/ and export the predictions as per-timestep VTU files with the
same layout as the COMSOL ground truth (export_vtu.py):

    data_full/compare_vtu/predict_<model>/<split>/runN/runN.pvd
    data_full/compare_vtu/predict_<model>/<split>/runN/vtu/runN_000.vtu ... runN_050.vtu
    data_full/compare_vtu/predict_<model>/checkpoint.txt
    data_full/compare_vtu/metrics_<model>.csv

<model> is "geotransolver" or "mgn", taken from the training run. Everything else
(features, number of frames, normalization stats, checkpoint) is read from the
training run folder: <run_dir>/.hydra/config.yaml, <run_dir>/stats/,
<run_dir>/checkpoints/ (latest .mdlus).

Fields per frame (point data, tetrahedral cells):
    displacement         predicted displacement relative to t0 (m)
    error_displacement   |predicted - true| position error (m)
    stress_vm            predicted von Mises stress (MPa)
    error_stress_vm      predicted - true (MPa)
    node_type            0 plate, 1 actuator, 3 clamped

metrics_<model>.csv: disp, ux, uy, uz, stress_vm error in percent, each the relative
L2 error 100 * ||pred - true|| / ||true|| over the plate nodes (node_type != 1) and
all 50 predicted frames of a run. The actuator nodes are left out: their motion is
prescribed (an input), not something the model has to learn. The last rows
(run = "mean") average the runs of each split and of all runs.

Usage:
    python export_pred_vtu.py --run_dir ../outputs_geotransolver
    python export_pred_vtu.py --run_dir ../outputs_mgn --splits test --overwrite
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import tempfile
import zipfile

import numpy as np
import pyvista as pv
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)  # local physicsnemo source
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, HERE)

import datapipe  # noqa: E402
import rollout  # noqa: E402
from export_vtu import run_paths, tetra_grid, write_pvd  # noqa: E402
from vtp_reader import Reader, find_run_folders  # noqa: E402

SPLITS = ("train", "val", "test")
MODEL_TAGS = {"GeoTransolverOneShot": "geotransolver", "GeoTransolverOneShotPlate": "geotransolver",
              "MeshGraphNetOneShot": "mgn"}
DISP_RE = re.compile(r"^displacement_t(\d+\.\d+)$")


def latest_checkpoint(run_dir: str) -> str:
    """Latest epoch in <run_dir>/checkpoints/. (checkpoints/best/, lowest val/MSE, is NOT the default:
    val/MSE does not track the relative L2 error well, see experiments/EXPERIMENT_LOG.md G5.
    Pass --ckpt <run_dir>/checkpoints/best/<file>.mdlus to use it.)"""
    ckpts = glob.glob(os.path.join(run_dir, "checkpoints", "*.mdlus"))
    if not ckpts:
        raise FileNotFoundError(f"no .mdlus checkpoint in {run_dir}/checkpoints")
    return max(ckpts, key=lambda p: int(re.search(r"\.(\d+)\.mdlus$", p).group(1)))


def load_model(ckpt: str, device: str):
    """Rebuild the model class named in the .mdlus args.json and load its weights."""
    with zipfile.ZipFile(ckpt) as z:
        meta = json.loads(z.read("args.json"))
    kwargs = {k: v for k, v in meta["__args__"].items() if k != "args"}
    model = getattr(rollout, meta["__name__"])(**kwargs)
    model.load(ckpt)
    return model.to(device).eval(), meta["__name__"]


def rel_l2_pct(pred: np.ndarray, true: np.ndarray) -> float:
    """100 * ||pred - true||_2 / ||true||_2 over all entries."""
    return float(100.0 * np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-12))


def build_dataset(cfg, split_dir: str, stats_dir: str, global_features_path: str):
    """Same dataset class and features as in training; split='validation' loads the
    training stats instead of recomputing (and overwriting) them."""
    cls = getattr(datapipe, cfg.datapipe._target_.split(".")[-1])
    n = len(find_run_folders(split_dir))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="export_pred_vtu_") as tmp:
        os.chdir(tmp)  # the reader creates an empty ./output_<run> folder per run
        try:
            return cls(
                name="predict", reader=Reader(), data_dir=split_dir,
                global_features_filepath=global_features_path,
                global_features=list(cfg.datapipe.global_features),
                split="validation", num_samples=n, num_steps=int(cfg.training.num_time_steps),
                static_features=list(cfg.datapipe.static_features),
                dynamic_targets=list(cfg.datapipe.dynamic_targets),
                stats_dir=stats_dir, sample_type="all_time_steps",
            )
        finally:
            os.chdir(cwd)


@torch.no_grad()
def export_split(model, ds, split, data_dir, args, out_root, targets, device, rows, r2acc):
    vtp_paths = find_run_folders(os.path.join(data_dir, split))
    names = [os.path.splitext(os.path.basename(p))[0] for p in vtp_paths]
    stats = dict(
        node={k: v.to(device) for k, v in ds.node_stats.items()},
        edge={k: v.to(device) for k, v in getattr(ds, "edge_stats", {}).items()},
        feature={k: v.to(device) for k, v in ds.feature_stats.items()},
    )
    mean = stats["node"]["pos_mean"].view(1, 1, -1)
    std = stats["node"]["pos_std"].view(1, 1, -1)
    wanted = set(args.runs.split(",")) if args.runs else None

    for i, (run, path) in enumerate(zip(names, vtp_paths)):
        if wanted and run not in wanted:
            continue
        sample = ds[i].to(device)
        pred = model(sample=sample, data_stats=stats)  # [N, T, Fo]
        true = sample.node_target

        coords0 = (sample.node_features["coords"] * std[0] + mean[0]).cpu().numpy()  # [N,3]
        pred_pos = (pred[:, :, :3] * std + mean).cpu().numpy()
        true_pos = (true[:, :, :3] * std + mean).cpu().numpy()
        extra_pred = {k: pred[:, :, 3 + j].cpu().numpy() for j, k in enumerate(targets)}
        extra_true = {k: true[:, :, 3 + j].cpu().numpy() for j, k in enumerate(targets)}

        src = pv.read(path)
        node_type = np.asarray(src.point_data["node_type"])
        plate = node_type != 1
        pred_disp = pred_pos - coords0[:, None]
        true_disp = true_pos - coords0[:, None]
        row = {"run": run, "split": split,
               "disp_error_pct": rel_l2_pct(pred_disp[plate], true_disp[plate])}
        for c, a in enumerate("xyz"):
            row[f"u{a}_error_pct"] = rel_l2_pct(pred_disp[plate][..., c], true_disp[plate][..., c])
        for k in targets:
            row[f"{k}_error_pct"] = rel_l2_pct(extra_pred[k][plate], extra_true[k][plate])
        rows.append(row)
        errs = ", ".join(f"{c.replace('_error_pct', '')} {v:.1f}%" for c, v in row.items() if c.endswith("_pct"))

        # pooled R^2 per split: accumulate sums over all plate nodes and frames
        pairs = {"disp": (np.linalg.norm(pred_disp[plate], axis=-1), np.linalg.norm(true_disp[plate], axis=-1))}
        for k in targets:
            pairs[k] = (extra_pred[k][plate], extra_true[k][plate])
        for k, (p_, t_) in pairs.items():
            a = r2acc.setdefault(split, {}).setdefault(k, np.zeros(4))  # n, sum y, sum y^2, sse
            a += [t_.size, t_.sum(), np.square(t_).sum(), np.square(p_ - t_).sum()]

        if args.no_vtu:
            print(f"{run} ({split}): {errs}")
            continue

        pvd_path, vtu_dir = run_paths(out_root, split, run)
        if os.path.exists(pvd_path) and not args.overwrite:
            print(f"{run} ({split}): VTU already exists, skipping export | {errs}")
            continue
        os.makedirs(vtu_dir, exist_ok=True)
        times = sorted(float(m.group(1)) for n in src.point_data.keys() if (m := DISP_RE.match(n)))
        base = tetra_grid(src)
        pos_err = np.linalg.norm(pred_pos - true_pos, axis=-1)
        entries = []
        for f, t in enumerate(times):
            grid = base.copy()
            grid.point_data["node_type"] = node_type
            if f == 0:  # undeformed input
                grid.points = coords0
                grid.point_data["displacement"] = np.zeros_like(coords0)
                grid.point_data["error_displacement"] = np.zeros(len(coords0))
                for k in targets:
                    grid.point_data[k] = np.zeros(len(coords0))
                    grid.point_data[f"error_{k}"] = np.zeros(len(coords0))
            else:
                grid.points = pred_pos[:, f - 1]
                grid.point_data["displacement"] = pred_disp[:, f - 1]
                grid.point_data["error_displacement"] = pos_err[:, f - 1]
                for k in targets:
                    grid.point_data[k] = extra_pred[k][:, f - 1]
                    grid.point_data[f"error_{k}"] = extra_pred[k][:, f - 1] - extra_true[k][:, f - 1]
            grid.field_data["TimeValue"] = [t]
            fname = f"{run}_{f:03d}.vtu"
            grid.save(os.path.join(vtu_dir, fname), binary=True)
            entries.append((t, f"vtu/{fname}"))
        write_pvd(pvd_path, entries)
        print(f"{run} ({split}): wrote {len(entries)} frames | {errs}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="Training run folder, e.g. ../outputs_geotransolver")
    p.add_argument("--ckpt", default=None, help="Default: latest epoch .mdlus in <run_dir>/checkpoints")
    p.add_argument("--data_dir", default=os.path.join(PROJECT_DIR, "data_full", "vtk"))
    p.add_argument("--compare_dir", default=os.path.join(PROJECT_DIR, "data_full", "compare_vtu"),
                   help="Where predict_<model>/, metrics_<model>.csv and summary_<model>.json go.")
    p.add_argument("--global_features",
                   default=os.path.join(PROJECT_DIR, "dataset_generation", "global_features.json"))
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--runs", default=None, help="Comma-separated run names.")
    p.add_argument("--overwrite", action="store_true", help="Re-export runs that already exist.")
    p.add_argument("--no_vtu", action="store_true", help="Only compute metrics, write no VTU files.")
    p.add_argument("--tag", default=None,
                   help="Output name instead of the model type, e.g. geotransolver_final -> predict_geotransolver_final/, "
                        "metrics_geotransolver_final.csv (default: geotransolver / mgn).")
    args = p.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    ckpt = os.path.abspath(args.ckpt or latest_checkpoint(run_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_name = load_model(ckpt, device)
    tag = args.tag or MODEL_TAGS[model_name]
    targets = list(cfg.datapipe.dynamic_targets)
    out_root = os.path.join(os.path.abspath(args.compare_dir), f"predict_{tag}")
    metrics_path = os.path.join(os.path.abspath(args.compare_dir), f"metrics_{tag}.csv")
    os.makedirs(os.path.abspath(args.compare_dir), exist_ok=True)
    if not args.no_vtu:
        os.makedirs(out_root, exist_ok=True)
        with open(os.path.join(out_root, "checkpoint.txt"), "w") as f:
            f.write(os.path.relpath(ckpt, PROJECT_DIR).replace(os.sep, "/") + "\n")
    print(f"Model      : {model_name} ({tag}), checkpoint {os.path.relpath(ckpt, PROJECT_DIR)}")
    print(f"Output     : {out_root}")

    rows, r2acc = [], {}
    for split in args.splits.split(","):
        ds = build_dataset(cfg, os.path.join(args.data_dir, split), os.path.join(run_dir, "stats"),
                           args.global_features)
        export_split(model, ds, split, args.data_dir, args, out_root, targets, device, rows, r2acc)

    err_cols = ["disp_error_pct", "ux_error_pct", "uy_error_pct", "uz_error_pct"] + [f"{k}_error_pct" for k in targets]
    fields = ["run", "split"] + err_cols
    old = []
    if os.path.exists(metrics_path):
        with open(metrics_path, newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames == fields:
                old = [x for x in r if x["run"] != "mean"]
    done = {x["run"] for x in rows}
    rows = sorted([x for x in old if x["run"] not in done] + rows, key=lambda x: int(x["run"][3:]))
    means = []
    for split in list(SPLITS) + ["all"]:
        g = [x for x in rows if split == "all" or x["split"] == split]
        if g:
            means.append({"run": "mean", "split": split, **{c: float(np.mean([float(x[c]) for x in g])) for c in err_cols}})
    with open(metrics_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: (f"{float(v):.3f}" if k in err_cols else v) for k, v in x.items()} for x in rows + means)

    # summary of this call: mean / median relative L2 error and pooled R^2 per split
    summary = {"checkpoint": os.path.relpath(ckpt, PROJECT_DIR).replace(os.sep, "/"), "splits": {}}
    for split, acc in r2acc.items():
        g = [x for x in rows if x["split"] == split and x["run"] in done]
        entry = {"runs": len(g)}
        for c in err_cols:
            v = [float(x[c]) for x in g]
            entry[c.replace("_error_pct", "")] = {"mean": float(np.mean(v)), "median": float(np.median(v))}
        for k, (n_, sy, sy2, sse) in acc.items():
            entry.setdefault(k, {})["r2"] = float(1.0 - sse / (sy2 - sy * sy / n_))
        summary["splits"][split] = entry
    summary_path = os.path.join(os.path.abspath(args.compare_dir), f"summary_{tag}.json")
    json.dump(summary, open(summary_path, "w"), indent=1)

    print(f"\nMetrics: {metrics_path}\nAverage relative L2 error (%), plate nodes:")
    names = [c.replace("_error_pct", "") for c in err_cols]
    print(f"  {'split':<6}" + "".join(f"{n:>11}" for n in names))
    for m in means:
        print(f"  {m['split']:<6}" + "".join(f"{m[c]:>11.2f}" for c in err_cols))
    print(f"Summary (this call; mean / median / pooled R^2 per split): {summary_path}")
    for split, e in summary["splits"].items():
        print(f"  {split:<6} disp {e['disp']['mean']:.2f} / {e['disp']['median']:.2f} / R2 {e['disp']['r2']:.4f}"
              + "".join(f" | {k} {e[k]['mean']:.2f} / {e[k]['median']:.2f} / R2 {e[k]['r2']:.4f}" for k in targets))


if __name__ == "__main__":
    main()
