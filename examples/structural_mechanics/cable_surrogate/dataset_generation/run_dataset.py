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
Run every run*/ case written by generate_dataset.py (parallel WSL jobs) and convert each to
run*/cable.npz:

    time        [T]          ms
    pos         [T, N, 3]    node positions (mm)
    quat        [T, N, 4]    cross-section orientation (w, x, y, z), from the global angular velocity
    grip_pos    [T, 2, 3]    gripper A (node 1) and B (node N) positions
    grip_quat   [T, 2, 4]
    grip_force  [T, 2, 6]    force (kN) and moment (kN*mm) on the cable at A and B
    energy      [T, 3]       internal, kinetic, rotational kinetic energy
    params      JSON string  cable parameters (meta.json)

The th_to_csv CSV is deleted after conversion (about 12 MB per run); the binary T01 file stays.

Usage:
    python run_dataset.py --dataset ../dataset [--jobs 8] [--runs run1,run2]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import time

import numpy as np
import run_case as rc
from th_io import integrate_orientation, read_th


def convert(run_dir: str) -> dict:
    name = os.path.basename(run_dir)
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    n_nodes = meta["n_elem"] + 1
    csv_path = os.path.join(run_dir, f"{name}T01.csv")
    th = read_th(csv_path, n_nodes)
    t = th["time"]
    x0 = np.linspace(0.0, meta["params"]["length"], n_nodes)
    pos = np.stack([th["DX"] + x0, th["DY"], th["DZ"]], -1)
    quat = integrate_orientation(t, np.stack([th["VRX"], th["VRY"], th["VRZ"]], -1))
    ends = [0, n_nodes - 1]
    force = np.stack([th[k][:, ends] for k in ("FX", "FY", "FZ", "MX", "MY", "MZ")], -1)
    g = th["global"]
    energy = np.stack([g["INTERNAL ENERGY"], g["KINETIC ENERGY"], g["ROTATION ENERGY"]], -1)
    np.savez_compressed(os.path.join(run_dir, "cable.npz"), time=t.astype(np.float32), pos=pos.astype(np.float32),
                        quat=quat.astype(np.float32), grip_pos=pos[:, ends].astype(np.float32),
                        grip_quat=quat[:, ends].astype(np.float32), grip_force=force.astype(np.float32),
                        energy=energy.astype(np.float32), params=json.dumps(meta))
    os.remove(csv_path)
    # quick sanity numbers for the log
    tip_target = np.array(meta["keyframes"][-1][:3])
    return {"frames": int(len(t)), "tip_error_mm": float(np.linalg.norm(pos[-1, -1] - tip_target)),
            "min_z_mm": float(pos[:, :, 2].min()), "ke_end_over_ie": float(energy[-1, 1] / max(energy[-1, 0], 1e-30))}


def work(run_dir: str) -> dict:
    name = os.path.basename(run_dir)
    if os.path.exists(os.path.join(run_dir, "cable.npz")):
        return {"run": name, "status": "done before"}
    r = rc.run_case(run_dir, name, timeout=3600)
    out = {"run": name, "seconds": round(r["seconds"], 1), "returncode": r["returncode"]}
    if r["returncode"] != 0 or not os.path.exists(r["csv"]):
        out["status"] = "FAILED"
        out["stderr"] = r["stderr"][-500:]
        return out
    out.update(convert(run_dir))
    out["status"] = "ok"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--runs", default=None)
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(args.dataset, "run*")), key=lambda p: int(os.path.basename(p)[3:]))
    if args.runs:
        wanted = set(args.runs.split(","))
        dirs = [d for d in dirs if os.path.basename(d) in wanted]
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        for res in ex.map(work, dirs):
            results.append(res)
            print(json.dumps(res), flush=True)
    log = os.path.join(args.dataset, "run_log.json")
    old = json.load(open(log)) if os.path.exists(log) else []
    json.dump(old + results, open(log, "w"), indent=1)
    n_fail = sum(r.get("status") == "FAILED" for r in results)
    print(f"{len(results)} runs in {time.time() - t0:.0f} s, {n_fail} failed")


if __name__ == "__main__":
    main()
