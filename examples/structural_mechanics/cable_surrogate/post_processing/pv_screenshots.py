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
ParaView screenshots of exported runs (export_vtp.py), run with ParaView's pvpython:

    "C:\\Program Files\\ParaView 5.12.1\\bin\\pvpython.exe" pv_screenshots.py --root ../paraview --runs run131,run38 --out ../figures/paraview

For each run and time: the cable as a tube (radius x TUBE_SCALE for visibility) colored by
speed, arrows along the cross-section y axis every 5th node (twist), and the two gripper
frames (x red, y green, z blue). One PNG per run and time.
"""

import argparse
import json
import math
import os

from paraview.simple import (  # noqa: F401
    ColorBy, Delete, GetActiveViewOrCreate, GetAnimationScene, GetColorTransferFunction, GetScalarBar, Glyph,
    MaskPoints, PVDReader, Render, SaveScreenshot, Show, Text, Tube, UpdatePipeline)

TUBE_SCALE = 4.0
TIMES = [500, 1500, 2500, 3500, 4000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [1400, 800]
    view.Background = [1, 1, 1]
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    view.OrientationAxesVisibility = 1
    for name in args.runs.split(","):
        info = json.load(open(os.path.join(args.root, name, "info.json")))
        L = info["params"]["length"]
        cable = PVDReader(FileName=os.path.join(args.root, name, f"{name}.pvd"))
        grips = PVDReader(FileName=os.path.join(args.root, name, f"{name}_grippers.pvd"))
        tube = Tube(Input=cable)
        tube.Radius = info["radius_mm"] * TUBE_SCALE
        tube.NumberofSides = 16
        tube_d = Show(tube, view)
        ColorBy(tube_d, ("POINTS", "speed"))
        lut = GetColorTransferFunction("speed")
        lut.ApplyPreset("Turbo", True)
        lut.RescaleTransferFunction(0.0, 500.0)  # mm/s, same scale for every run
        tube_d.SetScalarBarVisibility(view, True)
        bar = GetScalarBar(lut, view)  # default text is white: invisible on the white background
        bar.Title = "speed (mm/s)"
        bar.ComponentTitle = ""
        bar.TitleColor = [0.1, 0.1, 0.1]
        bar.LabelColor = [0.1, 0.1, 0.1]
        bar.TitleFontSize = 14
        bar.LabelFontSize = 12
        mask = MaskPoints(Input=cable)
        mask.OnRatio = 5
        mask.GenerateVertices = 0
        mask.MaximumNumberofPoints = 1000
        arrows = Glyph(Input=mask, GlyphType="Arrow")
        arrows.OrientationArray = ["POINTS", "section_y"]
        arrows.ScaleArray = ["POINTS", "No scale array"]
        arrows.ScaleFactor = 0.07 * L
        arr_d = Show(arrows, view)
        arr_d.DiffuseColor = [0.1, 0.1, 0.1]
        arr_d.AmbientColor = [0.1, 0.1, 0.1]
        ColorBy(arr_d, None)
        axes = []
        for vec, rgb in (("axis_x", [0.9, 0.1, 0.1]), ("axis_y", [0.1, 0.7, 0.1]), ("axis_z", [0.1, 0.2, 0.9])):
            g = Glyph(Input=grips, GlyphType="Arrow")
            g.OrientationArray = ["POINTS", vec]
            g.ScaleArray = ["POINTS", "No scale array"]
            g.ScaleFactor = 0.12 * L
            d = Show(g, view)
            ColorBy(d, None)
            d.DiffuseColor = rgb
            d.AmbientColor = rgb
            axes.append(g)
        label = Text()
        p = info["params"]
        label_d = Show(label, view)
        label_d.FontSize = 14
        label_d.Color = [0.1, 0.1, 0.1]
        label_d.WindowLocation = "Upper Left Corner"
        # Z-up camera from the front-left, framed on the bounds of the WHOLE motion (all frames),
        # so every time of a run is shown with the same camera
        b = info["bounds_mm"]
        pad = 0.08 * L
        b = [b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad, b[4] - pad, b[5] + pad]
        c = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
        # paraview.simple.Render() resets the camera on a view's first render: render once now, so the
        # camera set below is not overwritten
        scene = GetAnimationScene()
        scene.UpdateAnimationUsingDataTimeSteps()
        Render(view)
        # explicit distance: view.ResetCamera(bounds) ignored the bounds in ParaView 5.12 and framed the
        # data of the current time (t = 0, the straight cable), so later frames fell out of view
        radius = 0.5 * math.sqrt((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2)
        direction = [-0.45, -0.8, 0.4]
        norm = math.sqrt(sum(v * v for v in direction))
        dist = radius / math.sin(math.radians(view.CameraViewAngle / 2.0)) * 0.95
        view.CameraFocalPoint = c
        view.CameraPosition = [c[i] + direction[i] / norm * dist for i in range(3)]
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraParallelProjection = 0
        for tm in TIMES:
            scene.AnimationTime = float(tm)
            label.Text = (f"{name}{' (extrapolation test)' if info.get('ood') else ''}  t = {tm} ms   "
                          f"L {p['length']:.0f} mm, EI_y {p['ei_y']:.1f}, EI_z/EI_y {p['ei_ratio']:.2f}, "
                          f"GJ/EI_y {p['gj_ratio']:.2f}, zeta {100 * p['zeta']:.1f}%   "
                          f"(tube radius x{TUBE_SCALE:g}; arrows: section y axis; gripper axes x/y/z = r/g/b)")
            Render(view)
            out = os.path.join(args.out, f"{name}_t{tm:04d}.png")
            SaveScreenshot(out, view, ImageResolution=[1400, 800])
            print("saved", out, "| camera focal", [round(v) for v in view.CameraFocalPoint],
                  "position", [round(v) for v in view.CameraPosition])
        for src in [label] + axes + [arrows, mask, tube, grips, cable]:
            Delete(src)


if __name__ == "__main__":
    main()
