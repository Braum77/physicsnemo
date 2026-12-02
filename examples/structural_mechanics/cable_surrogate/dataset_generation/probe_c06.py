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
PLAN.md C0.6: cost and quasi-static check of a realistic soft cable under a gripper motion.

1 m cable, 100 elements, E I = 5 kN*mm^2 (5e-3 N*m^2, a ~6 mm power cable), 50 g/m.
Node 1 is clamped (gripper A, still). Node 101 is gripper B: clamped in Y, YY, ZZ and
driven in X (towards A), Z (up) and XX (twist). 0-500 ms: gravity ramped in and damped
out; 500-2500 ms: the motion (cosine velocity profile: zero velocity at both ends), no damping.

Reports the wall time, the time step, and the kinetic / internal energy ratio during the
motion (quasi-static if small).

Usage:
    python probe_c06.py [--n_elem 100] [--name c06_n100]
"""

from __future__ import annotations

import argparse
import json
import os

import cable_deck as cd
import numpy as np
import run_case as rc
from th_io import read_th

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "verification")
T0, T_MOVE = 500.0, 2000.0          # ms
MOVE = {"X": -400.0, "Z": 200.0, "XX": np.pi}   # mm, mm, rad


def cosine_motion(node: int, dof: str, total: float, n: int = 60) -> cd.Motion:
    """Velocity (total / T)(1 - cos(2 pi s / T)) on [T0, T0 + T]: displacement `total`, smooth start and stop."""
    s = np.linspace(0.0, T_MOVE, n)
    v = total / T_MOVE * (1.0 - np.cos(2.0 * np.pi * s / T_MOVE))
    t = [0.0, T0 - 1e-3] + list(T0 + s) + [T0 + T_MOVE + 1e-3, 1e30]
    v = [0.0, 0.0] + list(v) + [0.0, 0.0]
    return cd.Motion(node, dof, t, v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_elem", type=int, default=100)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"c06_n{args.n_elem}"
    c = cd.CableSpec(length=1000.0, n_elem=args.n_elem, iyy=5.0, izz=5.0, ixx=10.0)
    tip = c.n_elem + 1
    case = cd.Case(name, c, fixed={1: "111 111", tip: "010 011"},
                   motions=[cosine_motion(tip, dof, total) for dof, total in MOVE.items()],
                   gravity_dir="Z", gravity_ramp=300.0, damp_alpha=0.12, damp_tstop=T0,
                   tstop=T0 + T_MOVE + 100.0, th_dt=10.0)
    d = os.path.join(OUT, name)
    cd.write_case(case, d)
    r = rc.run_case(d, name, timeout=7200)
    if r["returncode"] != 0:
        raise RuntimeError(r["stderr"])
    th = read_th(r["csv"], tip)
    g = th["global"]
    t = th["time"]
    moving = (t > T0) & (t < T0 + T_MOVE)
    ke = g["KINETIC ENERGY"] + g["ROTATION ENERGY"]
    ie = g["INTERNAL ENERGY"]
    ratio = ke[moving] / np.maximum(ie[moving], 1e-30)
    cycles = int(open(os.path.join(d, "engine.log")).read().split("TOTAL NUMBER OF CYCLES")[-1].split()[1])
    tip_xyz = np.array([th["DX"][-1, -1] + c.length, th["DY"][-1, -1], th["DZ"][-1, -1]])
    out = {"name": name, "n_elem": c.n_elem, "wall_s": r["seconds"], "cycles": cycles,
           "dt_ms": float(np.median(g["TIME STEP"][moving])),
           "ke_over_ie_max": float(ratio.max()), "ke_over_ie_mean": float(ratio.mean()),
           "tip_final_mm": tip_xyz.round(2).tolist(), "tip_DRX_final": float(th["DRX"][-1, -1]),
           "mid_final_mm": [float(th["DX"][-1, tip // 2] + c.node_x()[tip // 2 - 1]),
                            float(th["DY"][-1, tip // 2]), float(th["DZ"][-1, tip // 2])]}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(d, "c06_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
