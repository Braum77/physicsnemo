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
PLAN.md C0.4: check the beam-element cable against closed-form small-deflection solutions.

A 200 mm cable, 20 elements, node 1 clamped, deliberately stiff (E Iyy = 49, E Izz = 147,
G Ixx = 38.5 kN*mm^2) so that deflections stay small and the linear formulas apply. Loads
are ramped over 300 ms and held, with mass damping, so the final state is static.

    cantilever, gravity -z   tip deflection  w L^4 / (8 E Iyy), tip rotation w L^3 / (6 E Iyy)
    cantilever, gravity -y   tip deflection  w L^4 / (8 E Izz)   (Iyy != Izz: anisotropy)
    torsion, tip turned 0.5  clamp moment    G Ixx theta / L
    tension, tip moved 0.2   clamp force     E A delta / L

Usage:
    python verify_c04.py            # writes and runs verification/<case>/, prints the table
"""

from __future__ import annotations

import json
import os

import cable_deck as cd
import numpy as np
import run_case as rc
from th_io import read_th

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "verification")
CABLE = cd.CableSpec(length=200.0, n_elem=20, iyy=49.0, izz=147.0, ixx=100.0)
RAMP, TSTOP, ALPHA = 300.0, 600.0, 0.12
THETA, DELTA = 0.5, 0.2


def ramp_motion(node, dof, total):
    rate = total / RAMP
    return cd.Motion(node, dof, [0.0, RAMP, RAMP + 1e-3, 1e30], [rate, rate, 0.0, 0.0])


def main() -> None:
    c = CABLE
    tip = c.n_elem + 1
    common = dict(fixed={1: "111 111"}, damp_alpha=ALPHA, tstop=TSTOP, th_dt=5.0)
    cases = {
        "cant_z": cd.Case("cant_z", c, gravity_dir="Z", **common),
        "cant_y": cd.Case("cant_y", c, gravity_dir="Y", **common),
        "torsion": cd.Case("torsion", c, motions=[ramp_motion(tip, "XX", THETA)], **common),
        "axial": cd.Case("axial", c, motions=[ramp_motion(tip, "X", DELTA)], **common),
    }
    th = {}
    for name, case in cases.items():
        d = os.path.join(OUT, name)
        cd.write_case(case, d)
        r = rc.run_case(d, name)
        if r["returncode"] != 0:
            raise RuntimeError(f"{name} failed: {r['stderr']}")
        th[name] = read_th(r["csv"], c.n_elem + 1)

    w = c.rho * c.area * cd.G_MM_MS2   # weight per length, kN/mm
    L = c.length
    hold = lambda a: float(np.mean(a[-10:]))  # noqa: E731  last 50 ms (static)
    rows = [
        ("cantilever -z: tip deflection (mm)", -hold(th["cant_z"]["DZ"][:, -1]), w * L**4 / (8 * c.E * c.iyy)),
        ("cantilever -z: tip rotation (rad)", hold(th["cant_z"]["DRY"][:, -1]), w * L**3 / (6 * c.E * c.iyy)),
        ("cantilever -y: tip deflection (mm)", -hold(th["cant_y"]["DY"][:, -1]), w * L**4 / (8 * c.E * c.izz)),
        ("torsion: clamp moment (kN*mm)", -hold(th["torsion"]["MX"][:, 0]), c.G * c.ixx * THETA / L),
        ("tension: clamp force (kN)", -hold(th["axial"]["FX"][:, 0]), c.E * c.area * DELTA / L),
    ]
    ratio_fem = rows[0][1] / rows[2][1]
    rows.append(("anisotropy: deflection ratio z / y", ratio_fem, c.izz / c.iyy))
    result = []
    print(f"{'quantity':<40}{'FEM':>14}{'analytic':>14}{'error %':>10}")
    for name, fem, ana in rows:
        err = 100.0 * (fem - ana) / ana
        result.append({"quantity": name, "fem": fem, "analytic": ana, "error_pct": err})
        print(f"{name:<40}{fem:>14.6g}{ana:>14.6g}{err:>10.3f}")
    ok = all(abs(r["error_pct"]) < 2.0 for r in result)
    print("C0.4", "PASS" if ok else "FAIL", "(all errors < 2 %)")
    json.dump({"cable": c.__dict__, "rows": result, "pass": ok}, open(os.path.join(OUT, "c04_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
