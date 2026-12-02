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
OpenRadioss deck generator for a cable modelled as a chain of beam elements.

Units: kg, mm, ms (as the bumper beam example) -> force kN, stress GPa, moment kN*mm,
gravity 9.81e-3 mm/ms^2.

The cable lies along +x from x = 0 to x = L, nodes 1 .. n+1. Each /BEAM element gets
the orientation vector V = (0, 1, 0): local x along the cable, local y = global y,
local z = global z in the straight configuration. Anisotropy comes from
/PROP/BEAM (TYPE3), where the section is given directly:

    AREA  axial stiffness EA
    IYY   bending about local y  -> deflection in local z, stiffness E*Iyy
    IZZ   bending about local z  -> deflection in local y, stiffness E*Izz
    IXX   torsion                -> stiffness G*Ixx, G = E / (2 (1 + nu))

so the four stiffnesses are independent. Material /MAT/ELAST (law 1).

A case = cable + fixed nodes (/BCS) + prescribed motions (/IMPVEL on X, Y, Z, XX, YY, ZZ
of a node, each a velocity-vs-time function) + optional gravity (ramped) + optional mass
damping (/DAMP) + time-history output of every node (/TH/NODE).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

G_MM_MS2 = 9.81e-3  # gravity in mm/ms^2


@dataclass
class CableSpec:
    length: float = 1000.0      # mm
    n_elem: int = 100
    E: float = 1.0              # GPa
    nu: float = 0.3
    rho: float = 1.77e-6        # kg/mm^3 (50 g/m with A = 28.3 mm^2)
    area: float = 28.3          # mm^2
    iyy: float = 5.0            # mm^4, bending about local y
    izz: float = 5.0            # mm^4, bending about local z
    ixx: float = 10.0           # mm^4, torsion constant
    ishear: int = 0             # 0: with shear deformation (Timoshenko), 1: without

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def node_x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.n_elem + 1)


@dataclass
class Motion:
    """Prescribed velocity of one DOF of one node: v(t) linearly interpolated from (t, v) pairs."""

    node: int
    dof: str                    # X, Y, Z (mm/ms) or XX, YY, ZZ (rad/ms)
    t: list
    v: list


@dataclass
class Case:
    name: str
    cable: CableSpec
    fixed: dict = field(default_factory=dict)      # node -> "111 111" style flags (Tra rot)
    motions: list = field(default_factory=list)    # list[Motion]
    gravity_dir: str = ""                          # "", "X", "Y", "Z" (negative direction)
    gravity_ramp: float = 300.0                    # ms to ramp gravity from 0 to 1 g
    damp_alpha: float = 0.0                        # mass damping (1/ms), 0 = none
    damp_tstop: float = 1e30
    extra_damping: list = field(default_factory=list)  # more (alpha, tstart, tstop) windows, e.g. a settle phase
    tstop: float = 600.0                           # ms
    th_dt: float = 1.0                             # ms, time-history sampling
    anim_dt: float = 0.0                           # ms, 0 = no animation files


def _f(x: float) -> str:
    return f"{x:20.10g}"


def _i(x: int) -> str:
    return f"{x:10d}"


def write_case(case: Case, out_dir: str) -> tuple[str, str]:
    """Write <name>_0000.rad (starter) and <name>_0001.rad (engine). Returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    c = case.cable
    x = c.node_x()
    n_nodes = len(x)
    L = []
    w = L.append
    w("#RADIOSS STARTER")
    w("/BEGIN")
    w(case.name)
    w("      2022         0")
    w(f"{'kg':>20}{'mm':>20}{'ms':>20}")
    w(f"{'kg':>20}{'mm':>20}{'ms':>20}")
    w("/TITLE")
    w(case.name)
    # Idrot = 1: compute nodal rotations (DRX/DRY/DRZ); without it the rotation output stays 0
    w("/IOFLAG")
    w("#     Ipri                         Ioutp     Outyy   Irootyy     Idrot")
    w(_i(0) + " " * 20 + _i(0) + _i(0) + _i(0) + _i(1))
    # material, property, part
    w("/MAT/ELAST/1")
    w("cable")
    w("#              RHO_I")
    w(_f(c.rho))
    w("#                  E                  nu")
    w(_f(c.E) + _f(c.nu))
    w("/PROP/BEAM/1")
    w("cable_section")
    w("#             Ismstr")
    w(" " * 10 + _i(0))
    w("#                 Dm                  Df")
    w(_f(0.0) + _f(0.0))
    w("#               Area                 Iyy                 Izz                 Ixx")
    w(_f(c.area) + _f(c.iyy) + _f(c.izz) + _f(c.ixx))
    w("#     Wdof    Ishear")
    w("   000 000" + _i(c.ishear))
    w("/PART/1")
    w("cable")
    w(_i(1) + _i(1))
    # nodes and elements
    w("/NODE")
    for i, xi in enumerate(x, start=1):
        w(_i(i) + _f(xi) + _f(0.0) + _f(0.0))
    w("/BEAM/1")
    w("#  beam_ID  node_ID1  node_ID2  node_ID3                  Vx                  Vy                  Vz")
    for e in range(1, n_nodes):
        w(_i(e) + _i(e) + _i(e + 1) + _i(0) + _f(0.0) + _f(1.0) + _f(0.0))
    # node groups
    gid = 100

    def group(nodes, title):
        nonlocal gid
        gid += 1
        w(f"/GRNOD/NODE/{gid}")
        w(title)
        for k in range(0, len(nodes), 10):
            w("".join(_i(n) for n in nodes[k:k + 10]))
        return gid

    all_nodes = group(list(range(1, n_nodes + 1)), "all_nodes")
    # fixed nodes
    for k, (node, flags) in enumerate(sorted(case.fixed.items()), start=1):
        g = group([node], f"fixed_{node}")
        w(f"/BCS/{k}")
        w(f"fixed_{node}")
        w("#  Tra rot   skew_ID  grnod_ID")
        w(f"   {flags}" + _i(0) + _i(g))
    # functions + prescribed velocities
    fid = 0
    for k, m in enumerate(case.motions, start=1):
        fid += 1
        w(f"/FUNCT/{fid}")
        w(f"motion_{m.node}_{m.dof}")
        w("#                  X                   Y")
        for ti, vi in zip(m.t, m.v):
            w(_f(ti) + _f(vi))
        g = group([m.node], f"motion_{m.node}_{m.dof}")
        w(f"/IMPVEL/{k}")
        w(f"motion_{m.node}_{m.dof}")
        w("#funct_IDT       Dir   skew_ID sensor_ID  grnod_ID  frame_ID     Icoor")
        w(_i(fid) + f"{m.dof:>10}" + _i(0) + _i(0) + _i(g) + _i(0) + _i(0))
        w("#            Scale_x             Scale_y              Tstart               Tstop")
        w(_f(1.0) + _f(1.0) + _f(0.0) + _f(1e30))
    if case.gravity_dir:
        fid += 1
        w(f"/FUNCT/{fid}")
        w("gravity_ramp")
        w("#                  X                   Y")
        w(_f(0.0) + _f(0.0))
        w(_f(case.gravity_ramp) + _f(1.0))
        w(_f(1e30) + _f(1.0))
        w("/GRAV/1")
        w("gravity")
        w("#funct_IDT       DIR   skew_ID sensor_ID  grnod_ID                      Ascale_x            Fscale_Y")
        w(_i(fid) + f"{case.gravity_dir:>10}" + _i(0) + _i(0) + _i(all_nodes) + " " * 10 + _f(1.0) + _f(-G_MM_MS2))
    windows = ([(case.damp_alpha, 0.0, case.damp_tstop)] if case.damp_alpha > 0 else []) + list(case.extra_damping)
    for k, (alpha, tstart, tstop) in enumerate(windows, start=1):
        w(f"/DAMP/{k}")
        w(f"mass_damping_{k}")
        w("#              Alpha                Beta  grnod_id   skew_id              Tstart               Tstop")
        w(_f(alpha) + _f(0.0) + _i(all_nodes) + _i(0) + _f(tstart) + _f(tstop))
    # time history of every node
    w("/TH/NODE/1")
    w("all_nodes")
    w("#      var       var       var       var       var       var       var       var       var       var")
    w(f"{'DX':<10}{'DY':<10}{'DZ':<10}{'DRX':<10}{'DRY':<10}{'DRZ':<10}{'VRX':<10}{'VRY':<10}{'VRZ':<10}")
    w(f"{'REACX':<10}{'REACY':<10}{'REACZ':<10}{'REACXX':<10}{'REACYY':<10}{'REACZZ':<10}")
    w("#  elem_ID   skew_ID elem_name")
    for n in range(1, n_nodes + 1):
        w(_i(n) + _i(0) + f"node_{n}")
    w("/END")
    starter = os.path.join(out_dir, f"{case.name}_0000.rad")
    open(starter, "w", newline="\n").write("\n".join(L) + "\n")

    E = [
        f"/RUN/{case.name}/1/",
        _f(case.tstop),
        "/VERS/2022",
        "/TFILE/0",
        _f(case.th_dt),
        "/PRINT/-1000/55",
    ]
    if case.anim_dt > 0:
        E += ["/ANIM/DT", _f(0.0) + _f(case.anim_dt), "/ANIM/VECT/DISP", "/ANIM/VECT/DROT"]
    engine = os.path.join(out_dir, f"{case.name}_0001.rad")
    open(engine, "w", newline="\n").write("\n".join(E) + "\n")
    return starter, engine
