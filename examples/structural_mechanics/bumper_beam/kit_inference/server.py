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
Bumper beam surrogate inference server for the Kit-CAE extension
(omni.cae.bumper_surrogate). Runs in the PhysicsNeMo .venv (torch + physicsnemo),
so Kit's own Python does not need them.

The model (position-only GeoTransolverOneShot, outputs_geotransolver/) is loaded
once. A request gives the 5 DOE parameters; the beam mesh is scaled the same way
dataset_generation/generate_dataset.py scales the /NODE block (x, y*sy, z*sz about
the origin), and the model predicts the displacement of every node for the 50
frames after t0 (t = 2 ... 100 ms).

Endpoints (JSON):
    GET  /health    model, checkpoint, node count, parameter ranges of the training data
    GET  /mesh      base mesh (geo_scale 1, 1): points [N,3] (mm), quad faces [F,4], wall geometry
    POST /predict   {"geo_scale_y", "geo_scale_z", "velocity_x", "thickness_scale", "rwall_origin_y"}
                    -> {"points0": base64 float32 [N,3], "displacement": base64 float32 [51,N,3]
                        (frame 0 = zeros), "times_ms", "max_disp_mm", "elapsed_ms",
                        "extrapolation": [warnings]}

Usage:
    ..\\..\\..\\..\\.venv\\Scripts\\python.exe server.py              # http://127.0.0.1:8765
    ..\\..\\..\\..\\.venv\\Scripts\\python.exe server.py --port 8765 --run_dir ..\\outputs_geotransolver
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import sys
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pyvista as pv
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)  # local physicsnemo source
sys.path.insert(0, PROJECT_DIR)

import rollout  # noqa: E402
from datapipe import SimSample  # noqa: E402

GLOBAL_KEYS = ["velocity_x", "thickness_scale", "rwall_origin_y"]  # order used in training
PARAM_KEYS = ["geo_scale_y", "geo_scale_z"] + GLOBAL_KEYS
DT_MS = 2.0
WALL = {"diameter": 254.0, "origin_x": -170.0, "origin_z": 0.0, "axis": [0.0, 0.0, 1.0]}  # /RWALL/CYL/1


def latest_checkpoint(run_dir: str) -> str:
    ckpts = glob.glob(os.path.join(run_dir, "checkpoints", "*.mdlus"))
    return max(ckpts, key=lambda p: int(re.search(r"\.(\d+)\.mdlus$", p).group(1)))


def load_model(ckpt: str, device: str):
    with zipfile.ZipFile(ckpt) as z:
        meta = json.loads(z.read("args.json"))
    kwargs = {k: v for k, v in meta["__args__"].items() if k != "args"}
    model = getattr(rollout, meta["__name__"])(**kwargs)
    model.load(ckpt)
    return model.to(device).eval()


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode("ascii")


class Surrogate:
    def __init__(self, run_dir: str, base_vtp: str, global_features: str, device: str):
        self.device = device
        self.ckpt = latest_checkpoint(run_dir)
        self.model = load_model(self.ckpt, device)
        stats = json.load(open(os.path.join(run_dir, "stats", "node_stats.json")))
        self.pos_mean = torch.tensor(stats["pos_mean"], device=device)
        self.pos_std = torch.tensor(stats["pos_std"], device=device)
        mesh = pv.read(base_vtp)
        self.points = np.asarray(mesh.points, dtype=np.float32)  # t0 of a run with geo_scale (1, 1, 1)
        self.faces = mesh.faces.reshape(-1, 5)[:, 1:].astype(np.int32)  # all quads
        self.T = self.model.rollout_steps
        # parameter combinations seen in training, for the extrapolation warning
        gf = json.load(open(global_features))
        train = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(PROJECT_DIR, "data_full", "vtk", "train"))]
        self.train_params = np.array([[gf[r][k] for k in PARAM_KEYS] for r in train], dtype=np.float64)
        self.ranges = {k: [float(self.train_params[:, i].min()), float(self.train_params[:, i].max())]
                       for i, k in enumerate(PARAM_KEYS)}

    def extrapolation(self, p: dict) -> list[str]:
        """Outside the training range, or a (geometry, velocity) combination never trained on."""
        msgs = []
        for i, k in enumerate(PARAM_KEYS):
            lo, hi = self.ranges[k]
            if not lo - 1e-9 <= p[k] <= hi + 1e-9:
                msgs.append(f"{k} = {p[k]:g} is outside the training range [{lo:g}, {hi:g}]")
        geo = self.train_params[:, :2]
        span = np.array([self.ranges[k][1] - self.ranges[k][0] for k in PARAM_KEYS])
        x = np.array([p[k] for k in PARAM_KEYS])
        d = np.abs((self.train_params - x) / np.maximum(span, 1e-9)).max(axis=1)
        nearest = float(d.min())
        if nearest > 0.26:
            msgs.append(f"no training run within 26% of the parameter range (nearest: {100 * nearest:.0f}%)")
        same_geo = np.all(np.abs(geo - x[:2]) < 1e-6, axis=1)
        if same_geo.any():
            vels = sorted(set(self.train_params[same_geo, 2].tolist()))
            if all(abs(v - p["velocity_x"]) > 1.0 + 1e-9 for v in vels):
                msgs.append(f"this geometry was trained only with velocity_x in {vels}")
        return msgs

    @torch.no_grad()
    def predict(self, p: dict) -> dict:
        t0 = time.perf_counter()
        scale = np.array([1.0, p["geo_scale_y"], p["geo_scale_z"]], dtype=np.float32)
        pts = self.points * scale
        coords = (torch.from_numpy(pts).to(self.device) - self.pos_mean) / self.pos_std
        n = coords.shape[0]
        sample = SimSample(
            node_features={"coords": coords},
            node_target=torch.zeros(n, self.T, 3, device=self.device),  # only its shape is used
            global_features={k: torch.tensor(float(p[k]), device=self.device) for k in GLOBAL_KEYS},
        )
        stats = {"node": {"pos_mean": self.pos_mean, "pos_std": self.pos_std}, "edge": {}, "feature": {}}
        pred = self.model(sample=sample, data_stats=stats)  # [N, T, 3] normalized positions
        pos = pred[:, :, :3] * self.pos_std + self.pos_mean
        disp = (pos - torch.from_numpy(pts).to(self.device).unsqueeze(1)).permute(1, 0, 2).cpu().numpy()
        disp = np.concatenate([np.zeros((1, n, 3), np.float32), disp], axis=0)  # frame 0 = undeformed
        if self.device == "cuda":
            torch.cuda.synchronize()
        mag = np.linalg.norm(disp, axis=-1)
        return {
            "points0": b64(pts), "displacement": b64(disp), "shape": list(disp.shape),
            "times_ms": [DT_MS * i for i in range(disp.shape[0])],
            "max_disp_mm": float(mag.max()), "max_disp_per_frame_mm": mag.max(axis=1).tolist(),
            "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
            "extrapolation": self.extrapolation(p), "params": p,
        }


def make_handler(model: Surrogate):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": model.model.__class__.__name__,
                                 "checkpoint": os.path.relpath(model.ckpt, PROJECT_DIR).replace(os.sep, "/"),
                                 "nodes": int(len(model.points)), "frames": model.T + 1,
                                 "device": model.device, "ranges": model.ranges})
            elif self.path == "/mesh":
                self._send(200, {"points": model.points.round(4).tolist(), "faces": model.faces.tolist(),
                                 "wall": WALL})
            else:
                self._send(404, {"error": f"unknown path {self.path}"})

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, {"error": f"unknown path {self.path}"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                defaults = {"geo_scale_y": 1.0, "geo_scale_z": 1.0, "velocity_x": -5.0,
                            "thickness_scale": 1.0, "rwall_origin_y": 0.0}
                p = {k: float(req.get(k, defaults[k])) for k in PARAM_KEYS}
                out = model.predict(p)
                print(f"predict {p} -> max |u| {out['max_disp_mm']:.1f} mm in {out['elapsed_ms']:.0f} ms", flush=True)
                self._send(200, out)
            except Exception as e:  # noqa: BLE001 - report any failure to the client
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):  # keep the console for predict lines only
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run_dir", default=os.path.join(PROJECT_DIR, "outputs_geotransolver"))
    ap.add_argument("--base_vtp", default=os.path.join(PROJECT_DIR, "data_full", "vtk", "train", "run1.vtp"),
                    help="A run with geo_scale (1, 1, 1); its t0 mesh is the base geometry.")
    ap.add_argument("--global_features", default=os.path.join(PROJECT_DIR, "dataset_generation", "global_features.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Surrogate(os.path.abspath(args.run_dir), args.base_vtp, args.global_features, device)
    model.predict({"geo_scale_y": 1.0, "geo_scale_z": 1.0, "velocity_x": -5.0,
                   "thickness_scale": 1.0, "rwall_origin_y": 0.0})  # warm-up
    print(f"Bumper surrogate: {os.path.relpath(model.ckpt, PROJECT_DIR)} on {device}, {len(model.points)} nodes")
    print(f"Listening on http://{args.host}:{args.port}  (GET /health, GET /mesh, POST /predict)", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(model)).serve_forever()


if __name__ == "__main__":
    main()
