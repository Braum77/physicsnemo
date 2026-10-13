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
Render a Ground Truth / Prediction animation (GIF) for one inference run,
from the frame_*_exact.vtp / frame_*_pred.vtp files written by inference.py.
Uses PyVista's own renderer (solid shaded mesh, jet colormap, fixed
orthographic camera) rather than matplotlib, to match a clean FE-style
visualization.

By default renders one row per field (displacement magnitude, von Mises
stress, effective plastic strain) x two columns (Ground Truth, Prediction).
Stress/strain require the run's VTP to carry the dynamic targets (see
openradioss_dataset_gen/bumper_beam/templates/_inject_stress_strain.py and
conf/bumper_openradioss_oneshot.yaml's `dynamic_targets`); pass
--fields displacement to render position-only.

Usage:
    python make_true_pred_error_gif.py \
        --exact_dir ../outputs/exact_vtps_stress_final/rank0/run91 \
        --pred_dir ../outputs/predicted_vtps_stress_final/rank0/run91 \
        --reference_vtp ../data_full/test/run91.vtp \
        --output_gif run91_true_pred.gif \
        --fields displacement,stress_vm,effective_plastic_strain
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pyvista as pv

FIELD_SPECS = {
    "displacement": {
        "label": "Displacement Magnitude (mm)",
        "kind": "displacement",
    },
    "stress_vm": {
        "label": "von Mises Stress",
        "kind": "scalar",
        "exact_key": "exact_stress_vm",
        "pred_key": "pred_stress_vm",
    },
    "effective_plastic_strain": {
        "label": "Effective Plastic Strain",
        "kind": "scalar",
        "exact_key": "exact_effective_plastic_strain",
        "pred_key": "pred_effective_plastic_strain",
    },
}


def _sorted_frames(directory: str, suffix: str) -> list[str]:
    files = glob.glob(os.path.join(directory, f"*_{suffix}.vtp"))

    def frame_idx(path: str) -> int:
        m = re.search(r"(\d+)_" + suffix + r"\.vtp$", os.path.basename(path))
        return int(m.group(1))

    return sorted(files, key=frame_idx)


def build_multi_gif(
    exact_dir: str,
    pred_dir: str,
    reference_vtp: str,
    output_gif: str,
    fields: list[str] = ("displacement", "stress_vm", "effective_plastic_strain"),
    fps: int = 8,
    camera: str = "iso",
    cmap: str = "jet",
    window_size: tuple[int, int] | None = None,
) -> None:
    exact_files = _sorted_frames(exact_dir, "exact")
    pred_files = _sorted_frames(pred_dir, "pred")
    if not exact_files or not pred_files:
        raise FileNotFoundError(f"No frames found under {exact_dir} or {pred_dir}")

    ref = pv.read(reference_vtp)
    coords0 = ref.points.copy()
    faces = ref.faces.copy()

    exact_meshes = [pv.read(f) for f in exact_files]
    pred_meshes = [pv.read(f) for f in pred_files]

    exact_pos = np.stack([coords0] + [m.points for m in exact_meshes], axis=0)  # [T,N,3]
    pred_pos = np.stack([coords0] + [m.points for m in pred_meshes], axis=0)  # [T,N,3]
    T, N, _ = exact_pos.shape

    field_data = []  # (label, true_series[T,N], pred_series[T,N], vmax)
    for name in fields:
        spec = FIELD_SPECS[name]
        if spec["kind"] == "displacement":
            true_series = np.linalg.norm(exact_pos - coords0[None], axis=-1)
            pred_series = np.linalg.norm(pred_pos - coords0[None], axis=-1)
        else:
            true_series = np.zeros((T, N), dtype=np.float32)
            pred_series = np.zeros((T, N), dtype=np.float32)
            for t, m in enumerate(exact_meshes, start=1):
                if spec["exact_key"] not in m.point_data:
                    raise KeyError(
                        f"'{spec['exact_key']}' not found in {exact_files[t - 1]} — "
                        "this run's VTP may not have dynamic_targets injected "
                        "(see _inject_stress_strain.py), or the checkpoint's "
                        "config didn't include this target."
                    )
                true_series[t] = np.asarray(m.point_data[spec["exact_key"]]).squeeze()
                pred_series[t] = np.asarray(m.point_data[spec["pred_key"]]).squeeze()
        vmax = float(max(true_series.max(), pred_series.max(), 1e-6))
        field_data.append((spec["label"], true_series, pred_series, vmax))

    n_rows = len(field_data)
    if window_size is None:
        window_size = (1400, 620 * n_rows)
    plotter = pv.Plotter(shape=(n_rows, 2), off_screen=True, window_size=window_size)

    mesh_true_list, mesh_pred_list = [], []
    for row, (label, true_series, pred_series, vmax) in enumerate(field_data):
        mesh_true = pv.PolyData(exact_pos[0].copy(), faces)
        mesh_true[label] = true_series[0]
        mesh_pred = pv.PolyData(pred_pos[0].copy(), faces)
        mesh_pred[label] = pred_series[0]

        plotter.subplot(row, 0)
        plotter.add_mesh(
            mesh_true, scalars=label, cmap=cmap, clim=[0, vmax],
            show_scalar_bar=True, show_edges=False,
        )
        header = "Ground Truth (CAE/OpenRadioss)" if row == 0 else None
        if header:
            plotter.add_text(header, font_size=12)
        plotter.camera_position = camera
        plotter.camera.parallel_projection = True
        plotter.reset_camera()
        plotter.show_axes()

        plotter.subplot(row, 1)
        plotter.add_mesh(
            mesh_pred, scalars=label, cmap=cmap, clim=[0, vmax],
            show_scalar_bar=True, show_edges=False,
        )
        header = "Prediction (GeoTransolver)" if row == 0 else None
        if header:
            plotter.add_text(header, font_size=12)
        plotter.camera_position = camera
        plotter.camera.parallel_projection = True
        plotter.reset_camera()
        plotter.show_axes()

        mesh_true_list.append(mesh_true)
        mesh_pred_list.append(mesh_pred)

    plotter.open_gif(output_gif, fps=fps)
    plotter.write_frame()  # frame 0 (t=0, reference / no deformation)

    for t in range(1, T):
        for row, (label, true_series, pred_series, _vmax) in enumerate(field_data):
            mesh_true_list[row].points = exact_pos[t]
            mesh_true_list[row][label] = true_series[t]
            mesh_pred_list[row].points = pred_pos[t]
            mesh_pred_list[row][label] = pred_series[t]
        plotter.write_frame()

    plotter.close()
    print(f"Saved {output_gif} ({T} frames, {n_rows} field(s): {', '.join(fields)})")


def build_gif(
    exact_dir: str,
    pred_dir: str,
    reference_vtp: str,
    output_gif: str,
    fps: int = 8,
    camera: str = "iso",
    cmap: str = "jet",
    window_size: tuple[int, int] = (1600, 800),
) -> None:
    """Backward-compatible single-field (displacement only) entry point."""
    build_multi_gif(
        exact_dir, pred_dir, reference_vtp, output_gif,
        fields=["displacement"], fps=fps, camera=camera, cmap=cmap,
        window_size=window_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact_dir", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--reference_vtp", required=True)
    parser.add_argument("--output_gif", required=True)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--camera",
        default="iso",
        help="PyVista camera shorthand: iso, xy, xz, yz (or negated, e.g. -yz).",
    )
    parser.add_argument("--cmap", default="jet")
    parser.add_argument(
        "--fields",
        default="displacement,stress_vm,effective_plastic_strain",
        help="Comma-separated subset of: " + ", ".join(FIELD_SPECS.keys()),
    )
    args = parser.parse_args()
    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    build_multi_gif(
        args.exact_dir,
        args.pred_dir,
        args.reference_vtp,
        args.output_gif,
        fields=fields,
        fps=args.fps,
        camera=args.camera,
        cmap=args.cmap,
    )


if __name__ == "__main__":
    main()
