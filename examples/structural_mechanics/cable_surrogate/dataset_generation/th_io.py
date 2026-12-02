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
Read the node time history written by cable_deck.py (/TH/NODE, converted by th_to_csv).

th_to_csv labels the node columns only "var NN"; the order inside each node block is
OpenRadioss' own order, not the order of the /TH/NODE card. It was identified with cases
of known answer (verification/, EXPERIMENT_LOG.md C0.4):

    0-2   DX DY DZ        displacement (mm)
    3-5   VRX VRY VRZ     angular velocity (rad/ms)
    6-8   REACX..Z        reaction force, TIME-INTEGRATED (kN*ms): d/dt gives the force (kN)
    9-11  REACXX..ZZ      reaction moment, TIME-INTEGRATED (kN*mm*ms): d/dt gives the moment
    12-14 DRX DRY DRZ     rotation components (rad), with /IOFLAG Idrot = 1

The first 23 columns are global quantities (time, energies, momenta, mass, time step, ...).
"""

from __future__ import annotations

import csv

import numpy as np

N_GLOBAL = 23
NODE_VARS = ["DX", "DY", "DZ", "VRX", "VRY", "VRZ", "REACX", "REACY", "REACZ",
             "REACXX", "REACYY", "REACZZ", "DRX", "DRY", "DRZ"]


def read_th(csv_path: str, n_nodes: int) -> dict:
    """Returns {"time": [T], "global": {name: [T]}, var: [T, n_nodes]} for every NODE_VARS entry,
    plus force/moment arrays ("FX".."MZ") as time derivatives of the integrated reactions."""
    rows = list(csv.reader(open(csv_path)))
    header, a = rows[0], np.array(rows[1:], dtype=float)
    out = {"time": a[:, 0], "global": {h.strip(): a[:, i] for i, h in enumerate(header[:N_GLOBAL])}}
    expected = N_GLOBAL + len(NODE_VARS) * n_nodes
    if a.shape[1] != expected:
        raise ValueError(f"{csv_path}: {a.shape[1]} columns, expected {expected}")
    node = a[:, N_GLOBAL:].reshape(len(a), n_nodes, len(NODE_VARS))
    for k, name in enumerate(NODE_VARS):
        out[name] = node[:, :, k]
    t = out["time"]
    for src, dst in [("REACX", "FX"), ("REACY", "FY"), ("REACZ", "FZ"),
                     ("REACXX", "MX"), ("REACYY", "MY"), ("REACZZ", "MZ")]:
        out[dst] = np.gradient(out[src], t, axis=0)
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, quaternions as (w, x, y, z)."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, w = q[..., 1:], q[..., :1]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def integrate_orientation(t: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Cross-section orientation [T, N, 4] from the angular velocity [T, N, 3] (rad/ms).

    OpenRadioss VRX/VRY/VRZ are in the GLOBAL frame (checked in C0.3: integrating them as
    global keeps the section x axis on the centerline tangent, mean 0.056 deg), so each step
    left-multiplies: q_{k+1} = dq(omega_mid * dt) q_k. Starts at identity (straight cable along x)."""
    q = np.zeros(omega.shape[:-1] + (4,))
    q[0, ..., 0] = 1.0
    for k in range(len(t) - 1):
        wm = 0.5 * (omega[k] + omega[k + 1])
        norm = np.linalg.norm(wm, axis=-1, keepdims=True)
        axis = np.divide(wm, norm, out=np.zeros_like(wm), where=norm > 0)
        half = 0.5 * norm * (t[k + 1] - t[k])
        dq = np.concatenate([np.cos(half), axis * np.sin(half)], -1)
        q[k + 1] = quat_mul(dq, q[k])
        q[k + 1] /= np.linalg.norm(q[k + 1], axis=-1, keepdims=True)
    return q
