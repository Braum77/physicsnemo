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
Vehicle context for the Kit-CAE bumper surrogate (Part 10): extract the whole visible
vehicle of the CCSA 2012 Toyota Camry FE model (body structure, painted panels incl. hood,
doors and trunk lid, glass, wheels, lights, seats and dashboard) and place it so that its
front bumper beam sits where the OpenRadioss bumper beam is.

Source model (free, not redistributed here): CCSA / George Mason University,
2012 Toyota Camry Detailed Finite Element Model v5a, sponsored by FHWA.
https://www.ccsa.gmu.edu/models/2012-toyota-camry  (camry-detailed-v5a.key, LS-DYNA, mm)

Steps:
  1. read *PART titles, *NODE and *ELEMENT_SHELL (fixed-width LS-DYNA format);
  2. sort the parts into display groups by name (GROUPS below; first match wins) and drop
     everything else (spot welds, null shells, trim, airbags, suspension, exhaust, ...);
  3. transform to the bumper data frame: car front toward -x (the impact direction),
     beam along y, z up. The Camry model has its front at x = 0 and the rear at
     x = -4807 mm, so it is rotated 180 deg about z (x -> -x, y -> -y; a mirror would
     flip left and right). The front-center of the Camry bumper beam is moved onto the
     front-center of the OpenRadioss beam (x = -40 mm, y = 0, z = 0). Real sizes are
     kept for both: the OpenRadioss beam (2.0 m) is wider than the Camry's.
  4. write camry_vehicle.npz: points [N,3] float32 (mm), faces [F,4] int32 (triangles have
     n4 == n3), face_group [F] int8 (index into GROUPS), group_names.

Usage:
    python convert_camry.py --key C:/code/2-cae/samples/ccsa_camry_2012/2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key
    python convert_camry.py --key ... --stats      # list parts with element counts and bounds
"""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEAM_PID = 2000057  # 24_bumperfront
# OpenRadioss bumper beam (data_full/vtk/train/run1.vtp, t0): front face x = -40 mm, centered in y and z
TARGET_FRONT_CENTER = np.array([-40.0, 0.0, 0.0])

# display groups, in order (first match wins); the index is face_group, the names are what the
# Kit extension colors (scene.py VEHICLE_LOOKS)
DROP = re.compile(r"weld|null|trim|airbag|foam|spring|strutrod|exhaust|gastank|knuckle|steer|brake|"
                  r"subframe|motor|latch|_midlayer|_bottom|ipbeam|bumperextra", re.I)
GROUPS = [
    ("camry_bumper_beam", re.compile(r"^24_bumperfront$|bumpermidrail", re.I)),
    ("front_bumper_cover", re.compile(r"bumperfrontcover", re.I)),
    # glass panes only (not their bars, brackets, frames, rails or motors)
    ("glass", re.compile(r"windshield_top|windowrear_top|_door(front|rear|ear)window(small)?R?$", re.I)),
    ("tires", re.compile(r"tireouter|tireinner", re.I)),
    ("rims", re.compile(r"tirerim", re.I)),
    ("headlights", re.compile(r"headlight", re.I)),
    ("taillights", re.compile(r"taillight", re.I)),
    ("paint", re.compile(r"hoodouter|door(front|rear)?outer|frontdoorouter|reardoorouter|trunkouter|"
                         r"fenderfront|_sidepanelR?$|roofouter|bumperrearcover", re.I)),  # outer skins only
    ("interior", re.compile(r"seat|dashmain|dashdisplay|dashside|dashglove|dashknee|dashconsole|dashcenter", re.I)),
    ("structure", re.compile(r"rail|pillar|roof|floor|rocker|sill|xmember|tunnel|header|apron|cowl|wheel ?hous|"
                             r"wheelwell|radiatorframe|quarter|bodyside|fender|shotgun|firewall|shelfpanel|"
                             r"closeoutpanel|toeboard|struthousing|struttower|hoodinner|door.*inner|trunkinner|"
                             r"doorframe|windowframe|radiatorsupport|radiatorcrossmember", re.I)),
]


def read_key(path: str):
    parts, nodes, shells = {}, [], []
    section = None
    with open(path, encoding="latin-1") as f:
        lines = f.readlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("*"):
            kw = line.strip().upper()
            section = kw
            if kw == "*PART":
                j = i + 1
                while lines[j].startswith("$"):
                    j += 1
                title = lines[j].strip()
                k = j + 1
                while lines[k].startswith("$"):
                    k += 1
                parts[int(lines[k][:10])] = title
                i = k + 1
                section = None
                continue
        elif not line.startswith("$") and line.strip():
            if section == "*NODE":
                nodes.append((int(line[:8]), float(line[8:24]), float(line[24:40]), float(line[40:56])))
            elif section == "*ELEMENT_SHELL":
                shells.append((int(line[8:16]), int(line[16:24]), int(line[24:32]), int(line[32:40]),
                               int(line[40:48]) if line[40:48].strip() else int(line[32:40])))
        i += 1
    nodes = np.array(nodes, dtype=np.float64)
    shells = np.array(shells, dtype=np.int64)
    return parts, nodes, shells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="camry-detailed-v5a.key")
    ap.add_argument("--out", default=os.path.join(HERE, "camry_vehicle.npz"))
    ap.add_argument("--stats", action="store_true", help="print part statistics and exit")
    args = ap.parse_args()

    parts, nodes, shells = read_key(args.key)
    print(f"{len(parts)} parts, {len(nodes)} nodes, {len(shells)} shell elements")
    nid = nodes[:, 0].astype(np.int64)
    lut = np.full(nid.max() + 1, -1, dtype=np.int64)
    lut[nid] = np.arange(len(nid))
    xyz = nodes[:, 1:]
    pid = shells[:, 0]
    conn = lut[shells[:, 1:]]

    if args.stats:
        stats = []
        for p in np.unique(pid):
            m = pid == p
            pts = xyz[conn[m].reshape(-1)]
            stats.append({"pid": int(p), "name": parts.get(int(p), "?"), "elements": int(m.sum()),
                          "min": pts.min(0).round(0).tolist(), "max": pts.max(0).round(0).tolist()})
        json.dump(stats, open(os.path.join(HERE, "camry_parts_stats.json"), "w"), indent=0)
        print(f"wrote camry_parts_stats.json ({len(stats)} parts with shells)")
        return

    part_group = {}
    for p, t in parts.items():
        if DROP.search(t) and p != BEAM_PID:
            continue
        for gi, (_, rx) in enumerate(GROUPS):
            if rx.search(t) or (gi == 0 and p == BEAM_PID):
                part_group[p] = gi
                break
    keep_pids = list(part_group)
    m = np.isin(pid, keep_pids)
    faces_old = conn[m]
    lut_g = {p: g for p, g in part_group.items()}
    group = np.array([lut_g[p] for p in pid[m]], dtype=np.int8)
    print(f"kept {len(keep_pids)} parts, {m.sum()} elements")
    for gi, (gname, _) in enumerate(GROUPS):
        names = sorted(parts[p] for p, g in part_group.items() if g == gi)
        print(f"  {gname:<20} {int((group == gi).sum()):>8} faces, {len(names):>4} parts  e.g. {names[:4]}")

    # Camry frame -> bumper data frame: Camry front at x = 0, rear at x < 0, z up.
    # Rotate 180 deg about z so the front faces -x like the OpenRadioss beam.
    xyz = xyz * np.array([-1.0, -1.0, 1.0])
    beam_pts = xyz[conn[pid == BEAM_PID].reshape(-1)]
    lo, hi = beam_pts.min(0), beam_pts.max(0)
    print(f"Camry front bumper beam: x [{lo[0]:.0f}, {hi[0]:.0f}], y [{lo[1]:.0f}, {hi[1]:.0f}] "
          f"(length {hi[1] - lo[1]:.0f} mm), z [{lo[2]:.0f}, {hi[2]:.0f}]")
    front_center = np.array([lo[0], (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
    used = np.unique(faces_old.reshape(-1))
    remap = np.full(len(xyz), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pts = xyz[used] - front_center + TARGET_FRONT_CENTER
    faces = remap[faces_old].astype(np.int32)
    ground_z = float(xyz[:, 2].min() - front_center[2] + TARGET_FRONT_CENTER[2])
    np.savez_compressed(args.out, points=pts.astype(np.float32), faces=faces, face_group=group,
                        group_names=np.array([g for g, _ in GROUPS]),
                        beam_length_mm=float(hi[1] - lo[1]), ground_z=ground_z,
                        parts=json.dumps({int(p): parts[p] for p in keep_pids}))
    print(f"wrote {args.out}: {len(pts)} points, {len(faces)} faces; "
          f"car x [{pts[:, 0].min():.0f}, {pts[:, 0].max():.0f}], ground z = {ground_z:.0f} mm")


if __name__ == "__main__":
    main()
