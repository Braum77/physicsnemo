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
PLAN.md C1.1-C1.3: DoE of cable parameters and gripper trajectories -> OpenRadioss decks.

Gripper A (node 1) holds the cable at the origin. Gripper B (node n+1) starts at (L, 0, 0)
and moves; all 6 DOFs of B are prescribed (/IMPVEL), so B is a rigid grip.

Time line (ms):
    0 - 500       gravity ramped in (300 ms), strong settle damping
    500 - 3500    gripper B moves through 4 keyframes (cubic Hermite, zero velocity at start
                  and end)
    3500 - 4000   B holds still: the cable comes to rest through its own damping

Cable parameters (in distribution; units kg-mm-ms, E = 1 GPa so I = E*I in kN*mm^2):
    length 500-1000 mm; EI_y 2-20 kN*mm^2 (log-uniform); EI_z / EI_y 1-3; GJ / EI_y 0.2-2;
    area 10-40 mm^2 (axial stiffness); mass 20-80 g/m; damping ratio 1-5 %
    (mass damping alpha = 2 zeta omega_ref, omega_ref = 2 pi * 1 Hz).
Trajectory: end distance to A uniform in [0.25, 0.95] L (from slack loops to nearly taut), end
position with |y| <= 0.35 L, z in [-0.3, 0.4] L, x >= 0.1 L; 3 intermediate keyframes on the
straight path plus random offsets; B position x in [0.1, 0.95] L, |y| <= 0.35 L,
z in [-0.3, 0.4] L, distance to A <= L (no stretching) along the whole path; rotation: twist about x within +-pi, about y and z
within +-pi/3; speed <= 0.5 mm/ms, angular speed <= 6 rad/s.
--ood widens every range (stiffer, longer, more damped, faster, more twist) for the
extrapolation test set.

Usage:
    python generate_dataset.py --n 200 --out ../dataset --seed 0
    python generate_dataset.py --n 20 --out ../dataset_ood --seed 1 --ood
"""

from __future__ import annotations

import argparse
import json
import os

import cable_deck as cd
import numpy as np

N_ELEM = 100
T_SETTLE, T_MOVE, T_HOLD = 500.0, 3000.0, 500.0
OMEGA_REF = 2.0 * np.pi * 1e-3  # rad/ms (1 Hz)
DT_TABLE = 20.0                 # ms between points of the velocity tables

RANGES = {
    "in": dict(length=(500, 1000), ei_y=(2, 20), ei_ratio=(1, 3), gj_ratio=(0.2, 2), area=(10, 40),
               mass_g_per_m=(20, 80), zeta=(0.01, 0.05), twist=np.pi, tilt=np.pi / 3, vmax=0.5, wmax=6e-3),
    "ood": dict(length=(1000, 1300), ei_y=(20, 40), ei_ratio=(3, 4), gj_ratio=(2, 3), area=(40, 60),
                mass_g_per_m=(80, 100), zeta=(0.05, 0.08), twist=1.5 * np.pi, tilt=np.pi / 2, vmax=0.7, wmax=9e-3),
}


def hermite(times: np.ndarray, keys: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Hermite through keyframes, Catmull-Rom tangents, zero velocity at both ends.
    Returns value and derivative at t. keys: [K, D]."""
    m = np.zeros_like(keys)
    m[1:-1] = (keys[2:] - keys[:-2]) / (times[2:] - times[:-2])[:, None]
    seg = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    h = (times[seg + 1] - times[seg])[:, None]
    s = (t - times[seg])[:, None] / h
    p0, p1, m0, m1 = keys[seg], keys[seg + 1], m[seg] * h, m[seg + 1] * h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    val = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    der = (d00 * p0 + d10 * m0 + d01 * p1 + d11 * m1) / h
    return val, der


def sample_params(rng: np.random.Generator, r: dict) -> dict:
    u = lambda lo_hi: float(rng.uniform(*lo_hi))  # noqa: E731
    ei_y = float(np.exp(rng.uniform(np.log(r["ei_y"][0]), np.log(r["ei_y"][1]))))
    return dict(length=u(r["length"]), ei_y=ei_y, ei_ratio=u(r["ei_ratio"]), gj_ratio=u(r["gj_ratio"]),
                area=u(r["area"]), mass_g_per_m=u(r["mass_g_per_m"]), zeta=u(r["zeta"]))


def sample_trajectory(rng: np.random.Generator, L: float, r: dict, max_tries: int = 500):
    """Keyframes of gripper B (position and rotation-vector components, global) that respect the
    workspace, the distance to A (<= L: no stretching) and the speed limits along the whole path."""
    times = np.linspace(0.0, T_MOVE, 5)  # the start pose + 4 random keyframes (the last is the end pose)
    t = np.arange(0.0, T_MOVE + 1e-9, 2.0)
    start = np.array([L, 0.0, 0.0, 0.0, 0.0, 0.0])
    lo = np.array([0.1 * L, -0.35 * L, -0.3 * L, -r["twist"], -r["tilt"], -r["tilt"]])
    hi = np.array([0.95 * L, 0.35 * L, 0.4 * L, r["twist"], r["tilt"], r["tilt"]])
    # Target-directed with the end DISTANCE to A sampled uniformly in [0.25, 0.95] L: a random walk,
    # and then a uniform end position in a box, both left the cable nearly taut (min distance
    # 0.56-0.72 L, no slack loops; EXPERIMENT_LOG.md C1.2). Intermediate keyframes follow the
    # straight path with a random offset of up to 0.15 L / 0.4 rad.
    frac = times[1:-1] / times[-1]
    for _ in range(max_tries):
        d_end = rng.uniform(0.25, 0.95) * L
        y, z = rng.uniform(lo[1], hi[1]), rng.uniform(lo[2], hi[2])
        x2 = d_end**2 - y**2 - z**2
        if x2 < (0.1 * L) ** 2:
            continue
        end = np.concatenate([[np.sqrt(x2), y, z], rng.uniform(lo[3:], hi[3:])])
        mid = start + np.outer(frac, end - start)
        mid[:, :3] += rng.uniform(-0.15, 0.15, (len(frac), 3)) * L
        mid[:, 3:] += rng.uniform(-0.4, 0.4, (len(frac), 3))
        keys = np.vstack([start, np.clip(mid, lo, hi), end])
        val, der = hermite(times, keys, t)
        dist = np.linalg.norm(val[:, :3], axis=1)
        speed = np.linalg.norm(der[:, :3], axis=1)
        wspeed = np.linalg.norm(der[:, 3:], axis=1)
        # never farther than the cable length (no stretching), never folded onto gripper A
        if dist.max() <= L + 1e-6 and dist.min() >= 0.15 * L and speed.max() <= r["vmax"] and wspeed.max() <= r["wmax"]:
            return times, keys, dict(max_speed=float(speed.max()), max_omega=float(wspeed.max()),
                                     min_dist=float(dist.min()), max_dist=float(dist.max()))
    raise RuntimeError("no admissible trajectory found")


def build_case(name: str, p: dict, times: np.ndarray, keys: np.ndarray) -> cd.Case:
    L = p["length"]
    area = p["area"]
    cable = cd.CableSpec(length=L, n_elem=N_ELEM, E=1.0, nu=0.3, area=area,
                         rho=p["mass_g_per_m"] * 1e-6 / area,   # g/m -> kg/mm, / area -> kg/mm^3
                         iyy=p["ei_y"], izz=p["ei_y"] * p["ei_ratio"], ixx=p["ei_y"] * p["gj_ratio"] / (1.0 / 2.6))
    tip = N_ELEM + 1
    tt = np.arange(0.0, T_MOVE + 1e-9, DT_TABLE)
    _, der = hermite(times, keys, tt)
    motions = []
    for k, dof in enumerate(["X", "Y", "Z", "XX", "YY", "ZZ"]):
        tv = [0.0, T_SETTLE - 1e-3] + list(T_SETTLE + tt) + [T_SETTLE + T_MOVE + 1e-3, 1e30]
        vv = [0.0, 0.0] + list(der[:, k]) + [0.0, 0.0]
        motions.append(cd.Motion(tip, dof, tv, vv))
    alpha = 2.0 * p["zeta"] * OMEGA_REF
    return cd.Case(name, cable, fixed={1: "111 111"}, motions=motions, gravity_dir="Z", gravity_ramp=300.0,
                   damp_alpha=alpha, extra_damping=[(0.12, 0.0, T_SETTLE)],
                   tstop=T_SETTLE + T_MOVE + T_HOLD, th_dt=5.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--start", type=int, default=1, help="first run number")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    r = RANGES["ood" if args.ood else "in"]
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for i in range(args.start, args.start + args.n):
        name = f"run{i}"
        p = sample_params(rng, r)
        times, keys, stats = sample_trajectory(rng, p["length"], r)
        case = build_case(name, p, times, keys)
        d = os.path.join(args.out, name)
        cd.write_case(case, d)
        meta = {"params": p, "alpha": case.damp_alpha, "keyframe_times_ms": (times + T_SETTLE).tolist(),
                "keyframes": keys.tolist(), "trajectory": stats, "ood": args.ood,
                "t_settle": T_SETTLE, "t_move": T_MOVE, "t_hold": T_HOLD, "n_elem": N_ELEM}
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        summary[name] = meta
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"wrote {args.n} cases to {args.out}")


if __name__ == "__main__":
    main()
