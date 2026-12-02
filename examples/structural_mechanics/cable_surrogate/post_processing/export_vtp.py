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
Export runs (run*/cable.npz) as ParaView time series:

    <out>/<run>/<run>.pvd                 open this in ParaView
    <out>/<run>/vtp/<run>_NNN.vtp         one polyline per frame (every --every ms)
    <out>/<run>/<run>_grippers.pvd        the two gripper frames (points with axis vectors)

Point data on the cable:
    speed        |v| (mm/s), from the positions (central difference)
    section_y    cross-section y axis (unit vector): glyph it to see the twist
    section_z    cross-section z axis
    arc_length   distance along the cable from gripper A (mm)
Field data: radius (mm, from the section area, for the Tube filter), time (ms).

Usage:
    python export_vtp.py --dataset ../dataset --runs run1,run2 --out ../paraview
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset_generation"))
from th_io import quat_rotate  # noqa: E402


def write_pvd(path: str, entries: list[tuple[float, str]]) -> None:
    lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
    lines += [f'    <DataSet timestep="{t:g}" group="" part="0" file="{f}"/>' for t, f in entries]
    lines += ["  </Collection>", "</VTKFile>"]
    open(path, "w").write("\n".join(lines) + "\n")


def export_run(npz_path: str, out_root: str, every_ms: float) -> str:
    d = np.load(npz_path)
    meta = json.loads(str(d["params"]))
    name = os.path.basename(os.path.dirname(npz_path))
    t, pos, quat = d["time"], d["pos"].astype(np.float64), d["quat"].astype(np.float64)
    n = pos.shape[1]
    radius = float(np.sqrt(meta["params"]["area"] / np.pi))
    vel = np.gradient(pos, t, axis=0) * 1000.0  # mm/ms -> mm/s
    arc = np.linspace(0.0, meta["params"]["length"], n)
    frames = np.unique(np.searchsorted(t, np.arange(0.0, t[-1] + 1e-6, every_ms)).clip(0, len(t) - 1))
    run_dir = os.path.join(out_root, name)
    os.makedirs(os.path.join(run_dir, "vtp"), exist_ok=True)
    lines = np.hstack([[n], np.arange(n)])
    entries, grip_entries = [], []
    for k, i in enumerate(frames):
        poly = pv.PolyData(pos[i], lines=lines)
        poly.point_data["speed"] = np.linalg.norm(vel[i], axis=1)
        poly.point_data["section_y"] = quat_rotate(quat[i], np.array([0.0, 1.0, 0.0]))
        poly.point_data["section_z"] = quat_rotate(quat[i], np.array([0.0, 0.0, 1.0]))
        poly.point_data["arc_length"] = arc
        poly.field_data["radius"] = [radius]
        poly.field_data["time_ms"] = [float(t[i])]
        f = f"vtp/{name}_{k:03d}.vtp"
        poly.save(os.path.join(run_dir, f))
        entries.append((float(t[i]), f))
        grip = pv.PolyData(pos[i, [0, -1]])
        for axis, vec in (("axis_x", [1.0, 0, 0]), ("axis_y", [0, 1.0, 0]), ("axis_z", [0, 0, 1.0])):
            grip.point_data[axis] = quat_rotate(quat[i, [0, -1]], np.array(vec))
        g = f"vtp/{name}_grippers_{k:03d}.vtp"
        grip.save(os.path.join(run_dir, g))
        grip_entries.append((float(t[i]), g))
    write_pvd(os.path.join(run_dir, f"{name}.pvd"), entries)
    write_pvd(os.path.join(run_dir, f"{name}_grippers.pvd"), grip_entries)
    bounds = np.stack([pos.min(axis=(0, 1)), pos.max(axis=(0, 1))], -1).reshape(-1)  # xmin xmax ymin ...
    json.dump({"radius_mm": radius, "params": meta["params"], "frames": len(entries),
               "bounds_mm": bounds.round(1).tolist(), "ood": meta.get("ood", False)},
              open(os.path.join(run_dir, "info.json"), "w"), indent=1)
    return os.path.join(run_dir, f"{name}.pvd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", default=None, help="comma-separated; default: all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=50.0, help="ms between exported frames")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dataset, "run*", "cable.npz")))
    if args.runs:
        wanted = set(args.runs.split(","))
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in wanted]
    for f in files:
        print("wrote", export_run(f, args.out, args.every))


if __name__ == "__main__":
    main()
