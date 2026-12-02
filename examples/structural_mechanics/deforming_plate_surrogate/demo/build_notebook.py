"""Build deforming_plate_tutorial.ipynb (run it, then execute the notebook with nbconvert)."""
import os
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "deforming_plate_tutorial.ipynb")
cells = []


def md(s):
    cells.append(new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------- Overview
md(r'''
# Deforming Plate: GeoTransolver vs. MeshGraphNet, From Dataset to Animation

This notebook follows **[DEFORMING_PLATE_REPRODUCTION.md](../DEFORMING_PLATE_REPRODUCTION.md)** step by step. It uses the same pipeline and folder layout as the bumper beam example, on DeepMind's **deforming_plate** dataset (COMSOL, hyper-elastic plates pushed by a rigid actuator, tetrahedral meshes, 400 steps per run).

Two one-shot surrogates are trained on exactly the same data, inputs and targets, and compared:
- **GeoTransolver** (`rollout.GeoTransolverOneShot`): attention over the nodes plus a shared, compressed context.
- **MeshGraphNet** (`rollout.MeshGraphNetOneShot`): message passing over the mesh edges.

```
DeepMind tfrecords (meta.json + train/valid/test)
   -> dataset_generation/convert_to_vtp.py   -> data_full/vtk/{train,val,test}/runN.vtp  (51 frames per run)
   -> vtp_reader.Reader + datapipe            -> SimSample (coords + node-type flags, actuator stroke, targets)
   -> train.py (GeoTransolver | MeshGraphNet) -> outputs_geotransolver/, outputs_mgn/
   -> post_processing/export_vtu.py           -> data_full/compare_vtu/comsol/          (ground truth)
   -> post_processing/export_pred_vtu.py      -> data_full/compare_vtu/predict_<model>/ + metrics_<model>.csv
   -> plot_r2_scatter.py, make_compare_gif.py -> R^2 plots, Ground Truth | Prediction | Error animations
```

> **Full dataset (training on its first 1,000 runs).** 1,000 training runs (`train.tfrecord` has 1,200; the first 1,000 are used), all 100 validation runs, all 100 test runs, 60 epochs per model (60,000 training steps) on one 8 GB GPU. A first, small run (100 / 5 / 20 runs, 300 epochs) is kept in `archive_small_100/` and compared at the end. Everything below is computed from the real data and the real trained checkpoints; nothing is synthetic.
''')

# ---------------------------------------------------------------- Part 1
md(r'''
## Part 1 — Environment

Same Windows `.venv` as the bumper beam example (PhysicsNeMo editable install, CUDA PyTorch), plus:

| Package | Why | Note |
|---|---|---|
| `tfrecord` | read the DeepMind tfrecords without TensorFlow | `pip install tfrecord` |
| `torch_geometric` | graphs for MeshGraphNet | `pip install torch_geometric` (pure Python) |
| `torch_scatter` | MeshGraphNet message aggregation | **no wheel exists for PyTorch 2.14 + CUDA 13.0**, and building it needs nvcc + MSVC. `third_party/torch_scatter_shim/` is a small pure-PyTorch replacement (`scatter`, `segment_csr` via `Tensor.scatter_reduce_`): `pip install -e third_party/torch_scatter_shim` |

**Triton is not available on Windows.** MeshGraphNet's message-passing helper is wrapped in `@torch.compile`, whose default backend needs Triton. `rollout.py` turns TorchDynamo off when Triton is missing, so those functions run eagerly (same results).
''')

code(r'''
import sys, os

PROJECT_DIR = os.path.abspath(os.path.join(os.getcwd(), ".."))
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)  # local physicsnemo source
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "post_processing"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "dataset_generation"))

import torch, pyvista, torch_geometric, torch_scatter
import rollout  # also disables TorchDynamo when Triton is missing
import physicsnemo
from physicsnemo.nn.module.gnn_layers.graph_types import PYG_AVAILABLE

print("physicsnemo source :", physicsnemo.__file__)
print("torch              :", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("torch_geometric    :", torch_geometric.__version__)
print("torch_scatter      :", torch_scatter.__version__, "->", torch_scatter.__file__)
print("PyG available to MeshGraphNet:", PYG_AVAILABLE)
print("TorchDynamo disabled (no Triton):", torch._dynamo.config.disable)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
''')

# ---------------------------------------------------------------- Part 2
md(r'''
## Part 2 — Dataset: DeepMind deforming_plate

Each run is a hyper-elastic plate (tetrahedral mesh, about 1,000 nodes) that a rigid **actuator** pushes into and then releases. Three node types:

| `node_type` | Meaning | In the model |
|---|---|---|
| 0 | plate (free) | predicted |
| 1 | actuator (obstacle), prescribed motion | flag `is_obstacle`; its motion is given by the global input |
| 3 | handle, clamped | flag `is_handle` |

### 2.1 Download

The full dataset is 11.5 GB (train 1,200 / valid 100 / test 100 runs; the original README says 1,000 training runs, but the file holds 1,200), about 25 minutes at 6 MB/s:

```bash
cd dataset_generation/raw
U=https://storage.googleapis.com/dm-meshgraphnets/deforming_plate
curl -o meta.json $U/meta.json
curl -o train.tfrecord $U/train.tfrecord     # 9.9 GB, 1200 runs
curl -o valid.tfrecord $U/valid.tfrecord     # 0.8 GB, 100 runs
curl -o test.tfrecord  $U/test.tfrecord      # 0.8 GB, 100 runs
```

For a quick test, an HTTP range request for the start of a file gives its first runs (records are written one after another; `tfrecord_io.iter_records` stops cleanly at a truncated last record), e.g. `curl -r 0-1300000000 -o train_part.tfrecord $U/train.tfrecord` for about 157 runs. `convert_to_vtp.py` uses `<split>.tfrecord` if it exists, otherwise `<split>_part.tfrecord`.
''')

code(r'''
import json
import numpy as np
from tfrecord_io import iter_records, iter_trajectories

RAW = os.path.join(PROJECT_DIR, "dataset_generation", "raw")
meta = json.load(open(os.path.join(RAW, "meta.json")))
print("simulator:", meta["simulator"], "| steps per run:", meta["trajectory_length"])
for name, spec in meta["features"].items():
    print(f"  {name:<10} {spec['type']:<8} shape {spec['shape']}  {spec['dtype']}")
for s in ["train", "valid", "test"]:
    print(f"{s}.tfrecord: {os.path.getsize(os.path.join(RAW, f'{s}.tfrecord')) / 1e9:.2f} GB, "
          f"{sum(1 for _ in iter_records(os.path.join(RAW, f'{s}.tfrecord')))} runs")
''')

md(r'''
### 2.2 One raw run: how the actuator moves

The actuator moves in a straight line at constant speed (along x or z, depending on the run), turns around at step 360, and retracts by step 399. The plate follows it, and the stress rises with the push.
''')

code(r'''
import matplotlib.pyplot as plt

traj = next(iter_trajectories(os.path.join(RAW, "train.tfrecord"), os.path.join(RAW, "meta.json")))
nt = traj["node_type"][0, :, 0]
wp = traj["world_pos"]
obs = nt == 1
act = wp[:, obs].mean(1) - wp[0, obs].mean(0)                       # actuator centroid travel [400, 3]
plate_u = np.linalg.norm(wp[:, ~obs] - wp[0, ~obs], axis=2).max(1)   # max plate displacement [400]
stress = traj["stress"][:, ~obs, 0].max(1) / 1e6                     # max von Mises (MPa)

print(f"nodes {len(nt)} (plate {np.sum(nt == 0)}, actuator {obs.sum()}, clamped {np.sum(nt == 3)}), tetrahedra {traj['cells'].shape[1]}")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.3))
for c, a in enumerate("xyz"):
    ax[0].plot(act[:, c] * 100, label=a)
ax[0].set_title("actuator travel (cm)"); ax[0].legend()
ax[1].plot(plate_u * 100); ax[1].set_title("max plate displacement (cm)")
ax[2].plot(stress); ax[2].set_title("max von Mises stress (MPa)")
for a in ax:
    a.axvline(360, color="grey", ls=":"); a.set_xlabel("step"); a.grid(alpha=0.3)
plt.tight_layout(); plt.show()
''')

md(r'''
### 2.3 Convert to VTP (same format as the bumper beam pipeline)

`dataset_generation/convert_to_vtp.py` writes one VTP per run into `data_full/vtk/{train,val,test}/` and keeps **51 of the 400 steps** (`np.linspace(0, 399, 51)`), the same frame count as the bumper beam. The time label is `step / 1000` (the dataset has no physical time step), so the frames are `t0.000 ... t0.399`.

| VTP content | |
|---|---|
| points | t0 node coordinates (m) |
| faces | the 4 triangles of every tetrahedron, so the graph edges are all tetrahedron edges |
| field data | `tetra` (true cell connectivity, for the VTU export), `steps` |
| point data | `displacement_t*` (m), `stress_vm_t*` (**MPa**; Pa in the raw data), `node_type`, `is_obstacle`, `is_handle` |

Stress is stored in MPa so that its scale (0.01 to 1) is close to the normalized position channels. The training loss is one MSE over all output channels; in the bumper beam example a badly scaled extra channel pulled the position accuracy down.

**Global input:** `actuator_stroke_x/y/z_cm`, the actuator travel vector at its turning point (`global_features.json`).

```bash
cd dataset_generation
python convert_to_vtp.py          # 1000 / 100 / 100 runs (first 1,000 of the 1,200 training runs), about 2 min
```
''')

code(r'''
import pandas as pd
from collections import Counter

DATA_ROOT = os.path.join(PROJECT_DIR, "data_full", "vtk")
GLOBAL_FEATURES_PATH = os.path.join(PROJECT_DIR, "dataset_generation", "global_features.json")
runs_info = json.load(open(os.path.join(PROJECT_DIR, "dataset_generation", "runs.json")))
gf = json.load(open(GLOBAL_FEATURES_PATH))

split_runs = {s: sorted([r for r, v in runs_info["runs"].items() if v["split"] == s], key=lambda r: int(r[3:]))
              for s in ["train", "val", "test"]}
for s, rs in split_runs.items():
    n_nodes = [runs_info["runs"][r]["n_nodes"] for r in rs]
    print(f"{s:<5} {len(rs):>3} runs ({rs[0]} .. {rs[-1]}), nodes per run {min(n_nodes)} .. {max(n_nodes)}")
print("frames kept:", runs_info["frames"], "-> steps", runs_info["steps"][:4], "...", runs_info["steps"][-2:])

g = pd.DataFrame(gf).T
g["axis"] = g.abs().idxmax(axis=1).str[-4]
g["stroke_cm"] = np.linalg.norm(g[["actuator_stroke_x_cm", "actuator_stroke_y_cm", "actuator_stroke_z_cm"]], axis=1)
print("\nactuator stroke axis (all runs):", dict(Counter(g["axis"])))
print("stroke length (cm):", g["stroke_cm"].min().round(2), "..", g["stroke_cm"].max().round(2))

v = pyvista.read(os.path.join(DATA_ROOT, "train", "run1.vtp"))
print(f"\nrun1.vtp: {v.n_points} nodes, {len(v.field_data['tetra'])} tetrahedra, "
      f"{sum(k.startswith('displacement_t') for k in v.point_data.keys())} displacement frames")
''')

md(r'''
### 2.4 Ground truth to VTU (for ParaView)

`post_processing/export_vtu.py` writes each run as a VTU time series with the true tetrahedral cells:

```
data_full/compare_vtu/comsol/<split>/runN/runN.pvd              <- open in ParaView
data_full/compare_vtu/comsol/<split>/runN/vtu/runN_000.vtu ... runN_050.vtu
```

Point data: `displacement` (m), `stress_vm` (MPa), `node_type`. Runs that already exist are skipped.
''')

code(r'''
import subprocess
COMPARE_DIR = os.path.join(PROJECT_DIR, "data_full", "compare_vtu")

r = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "post_processing", "export_vtu.py")], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1] if r.returncode == 0 else r.stderr[-1500:])
for s in ["train", "val", "test"]:
    print(f"  comsol/{s:<5}: {len(os.listdir(os.path.join(COMPARE_DIR, 'comsol', s)))} runs")
gt = pyvista.read(os.path.join(COMPARE_DIR, "comsol", "test", split_runs["test"][0], "vtu", f"{split_runs['test'][0]}_045.vtu"))
print(gt)
''')

# ---------------------------------------------------------------- Part 3
md(r'''
## Part 3 — The two models

Both are **one-shot** surrogates: one forward pass maps the t0 mesh to all 50 future frames. Same inputs, same targets:

| | Shape | Notes |
|---|---|---|
| node coordinates (t0) | `[N, 3]` | N ≈ 800–1,300 nodes per run |
| node-type flags | `[N, 2]` | `is_obstacle`, `is_handle` (static features) |
| actuator stroke | `[1, 3]` | global input, cm |
| **output** | `[N, 50, 4]` | position (3) + von Mises stress (1), for 50 frames |

How the inputs enter each model:

| | GeoTransolver | MeshGraphNet |
|---|---|---|
| node features | coords + flags → encoder (`functional_dim = 5`) | coords + flags + actuator stroke copied to every node (`input_dim_nodes = 8`) |
| actuator stroke | global tokenizer → shared context `C_x` | part of every node's features |
| geometry | geometry tokenizer + ball-query local features → `C_x` and per-node features | the mesh edges themselves (`dx, dy, dz, |d|` per edge) |
| interaction | slice self-attention + cross-attention to `C_x`, 6 layers | 15 message-passing steps over the tetrahedron edges |
| reach | global in one layer (every node sees every slice) | local: one hop per step |
''')

code(r'''
import zipfile
from omegaconf import OmegaConf
from export_pred_vtu import build_dataset, latest_checkpoint, load_model

RUNS = {"geotransolver": os.path.join(PROJECT_DIR, "outputs_geotransolver"),
        "mgn": os.path.join(PROJECT_DIR, "outputs_mgn")}
NAMES = {"geotransolver": "GeoTransolver", "mgn": "MeshGraphNet"}
models, cfgs, test_sets = {}, {}, {}
for tag, run_dir in RUNS.items():
    cfgs[tag] = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    ckpt = latest_checkpoint(run_dir)
    models[tag], cls = load_model(ckpt, DEVICE)
    test_sets[tag] = build_dataset(cfgs[tag], os.path.join(DATA_ROOT, "test"), os.path.join(run_dir, "stats"), GLOBAL_FEATURES_PATH)
    n_par = sum(p.numel() for p in models[tag].parameters())
    print(f"{NAMES[tag]:<14} {cls:<22} {os.path.relpath(ckpt, PROJECT_DIR):<55} params {n_par:>10,}")

c = cfgs["geotransolver"].datapipe
print("\nstatic features :", list(c.static_features))
print("global features :", list(c.global_features))
print("dynamic targets :", list(c.dynamic_targets))
''')

md(r'''
The cell below runs one test sample through each model and records the intermediate tensor shapes with forward hooks.
''')

code(r'''
def trace(tag):
    model, ds = models[tag], test_sets[tag]
    stats = dict(node={k: v.to(DEVICE) for k, v in ds.node_stats.items()},
                 edge={k: v.to(DEVICE) for k, v in getattr(ds, "edge_stats", {}).items()},
                 feature={k: v.to(DEVICE) for k, v in ds.feature_stats.items()})
    s = ds[0].to(DEVICE)
    cap, hooks = {}, []
    if tag == "geotransolver":
        cb = model.context_builder
        hooks += [cb.geometry_tokenizer.register_forward_hook(lambda m, i, o: cap.update({"geometry tokens": o})),
                  cb.global_tokenizer.register_forward_hook(lambda m, i, o: cap.update({"global tokens": o})),
                  model.preprocess[0].register_forward_hook(lambda m, i, o: cap.update({"Encoder in": i[0], "Encoder out": o})),
                  model.blocks[0].register_forward_pre_hook(lambda m, a: cap.update({"X_n (GALE input)": a[0][0]})),
                  model.ln_mlp_out[0].register_forward_hook(lambda m, i, o: cap.update({"Decoder out": o}))]
    else:
        hooks += [model.node_encoder.register_forward_hook(lambda m, i, o: cap.update({"node features in": i[0], "node encoder out": o})),
                  model.edge_encoder.register_forward_hook(lambda m, i, o: cap.update({"edge features in": i[0], "edge encoder out": o})),
                  model.node_decoder.register_forward_hook(lambda m, i, o: cap.update({"Decoder out": o}))]
    with torch.no_grad():
        pred = model(sample=s, data_stats=stats)
    for h in hooks:
        h.remove()
    print(f"--- {NAMES[tag]} (test run {split_runs['test'][0]}, N = {s.node_features['coords'].shape[0]})")
    if tag == "mgn":
        print(f"{'graph edges':<22} {tuple(s.graph.edge_index.shape)}")
    for k, v in cap.items():
        shape = tuple(v.shape[1:]) if v.dim() == 3 else tuple(v.shape)
        print(f"{k:<22} {shape}")
    print(f"{'prediction':<22} {tuple(pred.shape)}   # [N, 50 frames, 3 position + 1 stress]")


for tag in RUNS:
    trace(tag)
''')

md(r'''
### Training

```powershell
cd examples\structural_mechanics\deforming_plate_surrogate
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_geotransolver   # -> outputs_geotransolver/
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_mgn             # -> outputs_mgn/
```

The data paths are built from the launch folder (`${hydra:runtime.cwd}`), so no absolute paths are needed on the command line. Both configs: 1,000 training runs, 100 validation runs, 60 epochs (60,000 steps), Muon optimizer, validation every 2 epochs, a checkpoint every 5 epochs. The two models were trained at the same time on one GPU.
''')

code(r'''
import re
for tag, run_dir in RUNS.items():
    log = open(os.path.join(run_dir, "train.log"), encoding="utf-8", errors="ignore").read()
    d = [float(x) for x in re.findall(r"Epoch \d+/\d+ .*?duration: ([\d.]+)s", log)]
    print(f"{NAMES[tag]:<14} epochs {len(d):>4}   median epoch {np.median(d):5.1f} s   total {sum(d) / 60:5.1f} min")
''')

md(r'''
### TensorBoard

```powershell
..\..\..\.venv\Scripts\python.exe -m tensorboard.main --logdir_spec geotransolver:outputs_geotransolver\tensorboard_logs,mgn:outputs_mgn\tensorboard_logs
```

The cell below reads the same event files: training loss and validation MSE (100 validation runs, every 2 epochs), and the **Ground Truth / Prediction / Error image** that `train.py` logs at each validation (Images tab).
''')

code(r'''
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB = {}
for tag, run_dir in RUNS.items():
    f = sorted(glob.glob(os.path.join(run_dir, "tensorboard_logs", "events.out.tfevents.*")))[-1]
    ea = EventAccumulator(f, size_guidance={"scalars": 0, "images": 0}); ea.Reload()
    TB[tag] = ea

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for tag, ea in TB.items():
    loss = ea.Scalars("loss"); val = ea.Scalars("val/MSE")
    ax[0].plot([e.step + 1 for e in loss], [e.value for e in loss], lw=1, label=NAMES[tag])
    ax[1].plot([e.step + 1 for e in val], [e.value for e in val], "o-", ms=3, label=NAMES[tag])
    print(f"{NAMES[tag]:<14} final train loss {loss[-1].value:.5f}   final val/MSE {val[-1].value:.5f}   "
          f"best val/MSE {min(e.value for e in val):.5f}")
for a, t in zip(ax, ["train loss (normalized)", "val/MSE (100 validation runs)"]):
    a.set_yscale("log"); a.set_xlabel("epoch"); a.set_title(t); a.grid(alpha=0.3); a.legend()
plt.tight_layout(); plt.show()
''')

md(r'''
At each validation `train.py` also logs a Ground Truth / Prediction / Error image of the first validation run (last frame) to the Images tab. The images logged during these two runs still carry the labels of the bumper beam renderer ("CAE/OpenRadioss", and "GeoTransolver" for both models); this is fixed for new runs. The cell below renders the same image, with the same function (`render_true_pred_error_image`), for the final checkpoint of each model.
''')

code(r'''
from make_true_pred_error_gif import COLUMN_HEADERS, render_true_pred_error_image
from vtp_reader import find_run_folders

val_vtp = find_run_folders(os.path.join(DATA_ROOT, "val"))[0]  # the run train.py logs
faces = pyvista.read(val_vtp).faces
fig, ax = plt.subplots(2, 1, figsize=(14, 11))
for a, tag in zip(ax, RUNS):
    ds = build_dataset(cfgs[tag], os.path.join(DATA_ROOT, "val"), os.path.join(RUNS[tag], "stats"), GLOBAL_FEATURES_PATH)
    st = dict(node={k: v.to(DEVICE) for k, v in ds.node_stats.items()},
              edge={k: v.to(DEVICE) for k, v in getattr(ds, "edge_stats", {}).items()},
              feature={k: v.to(DEVICE) for k, v in ds.feature_stats.items()})
    s = ds[0].to(DEVICE)
    with torch.no_grad():
        p = models[tag](sample=s, data_stats=st)
    mean, std = st["node"]["pos_mean"].view(1, 1, -1), st["node"]["pos_std"].view(1, 1, -1)
    c0 = s.node_features["coords"].unsqueeze(1) * std + mean
    tp = torch.cat([c0, s.node_target[:, :, :3] * std + mean], 1).transpose(0, 1).cpu().numpy() * 1000  # mm
    pp = torch.cat([c0, p[:, :, :3] * std + mean], 1).transpose(0, 1).cpu().numpy() * 1000
    z = torch.zeros_like(p[:, :1, 3])
    ts = {"stress_vm": torch.cat([z, s.node_target[:, :, 3]], 1).T.cpu().numpy()}
    ps = {"stress_vm": torch.cat([z, p[:, :, 3]], 1).T.cpu().numpy()}
    img = render_true_pred_error_image(tp[0], faces, tp, pp, fields=["displacement", "stress_vm"],
                                       true_scalars=ts, pred_scalars=ps,
                                       headers=(COLUMN_HEADERS[0], f"Prediction ({NAMES[tag]})", COLUMN_HEADERS[2]))
    a.imshow(img); a.axis("off")
    a.set_title(f"{NAMES[tag]}: validation run {os.path.splitext(os.path.basename(val_vtp))[0]}, last frame (final checkpoint)")
plt.tight_layout(); plt.show()
''')


# ---------------------------------------------------------------- Part 4
md(r'''
## Part 4 — Predictions, VTU export and comparison

### 4.1 Export both models to VTU

`post_processing/export_pred_vtu.py --run_dir <outputs_*>` runs the latest checkpoint of a training run on every run (train, val, test). It reads the features, frame count and normalization stats from the run folder, so the same script works for both models:

```
data_full/compare_vtu/
  comsol/<split>/runN/                  ground truth
  predict_geotransolver/<split>/runN/   runN.pvd + vtu/ (same frames as comsol)
  predict_mgn/<split>/runN/
  metrics_geotransolver.csv, metrics_mgn.csv
```

Point data in the prediction VTUs: `displacement`, `error_displacement` (m), `stress_vm`, `error_stress_vm` (MPa), `node_type`.

**Error metric**: relative L2 error in percent, `100 × ‖pred − true‖ / ‖true‖`, over the **plate nodes** (`node_type ≠ 1`) and all 50 predicted frames of a run. The actuator nodes are left out because their motion is an input.
''')

code(r'''
for tag, run_dir in RUNS.items():
    r = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "post_processing", "export_pred_vtu.py"), "--run_dir", run_dir],
                       capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    print(f"=== {NAMES[tag]}")
    print("\n".join(out[0:1] + out[-6:]) if r.returncode == 0 else r.stderr[-2000:])
''')

code(r'''
ERR = ["disp_error_pct", "stress_vm_error_pct"]  # ux / uy / uz: see the note below the error-bar figures
metrics = {tag: pd.read_csv(os.path.join(COMPARE_DIR, f"metrics_{tag}.csv")) for tag in RUNS}
summary = pd.concat({NAMES[t]: m[m.run == "mean"].set_index("split")[ERR] for t, m in metrics.items()}, names=["model"])
print("Average relative L2 error (%), plate nodes (rows with run = mean in metrics_<model>.csv):")
display(summary.round(2))

# 100 test runs: one bar per run is unreadable, so show the distribution (left) and the
# run-by-run comparison (right). Log scales, because a few runs with a short actuator
# stroke (small true displacement) have relative errors above 100 %.
test_runs = split_runs["test"]
per_run = {tag: m.set_index("run").loc[test_runs] for tag, m in metrics.items()}
stroke = pd.Series({r: np.linalg.norm(list(gf[r].values())) for r in test_runs})
fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
for row, (col, label) in enumerate([("disp_error_pct", "displacement"), ("stress_vm_error_pct", "von Mises stress")]):
    for tag, t in per_run.items():
        v = np.sort(t[col].values)
        ax[row, 0].plot(np.arange(1, len(v) + 1), v, "o-", ms=2.5, lw=1,
                        label=f"{NAMES[tag]}: median {np.median(v):.1f} %, mean {v.mean():.1f} %")
    ax[row, 0].set_yscale("log"); ax[row, 0].set_xlabel("test runs, sorted by error")
    ax[row, 0].set_ylabel("relative L2 error (%)"); ax[row, 0].set_title(f"{label}: error distribution, {len(test_runs)} test runs")
    ax[row, 0].grid(alpha=0.3, which="both"); ax[row, 0].legend(fontsize=8)

    g, m = per_run["geotransolver"][col], per_run["mgn"][col]
    sc = ax[row, 1].scatter(g, m, c=stroke[test_runs], cmap="viridis", s=18)
    lo, hi = min(g.min(), m.min()) * 0.8, max(g.max(), m.max()) * 1.25
    ax[row, 1].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[row, 1].set_xscale("log"); ax[row, 1].set_yscale("log"); ax[row, 1].set_xlim(lo, hi); ax[row, 1].set_ylim(lo, hi)
    worst = (g + m).idxmax()
    ax[row, 1].annotate(f"{worst} (stroke {stroke[worst]:.1f} cm)", (g[worst], m[worst]), xytext=(-110, 0),
                        textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.8))
    ax[row, 1].set_xlabel("GeoTransolver error (%)"); ax[row, 1].set_ylabel("MeshGraphNet error (%)")
    ax[row, 1].set_title(f"{label}, per test run: GeoTransolver better on {(g < m).sum()} / {len(g)} (above the line)")
    ax[row, 1].grid(alpha=0.3, which="both")
    fig.colorbar(sc, ax=ax[row, 1], label="actuator stroke (cm)")
plt.tight_layout(); plt.show()

print(f"correlation of stroke length and log(GeoTransolver disp error): "
      f"{np.corrcoef(stroke[test_runs], np.log(per_run['geotransolver']['disp_error_pct']))[0, 1]:.2f}")
''')

md(r'''
The left column shows how the 100 test errors of each model are distributed (sorted, log scale); the right column compares the two models run by run: every dot is one test run, and a dot above the dashed line means MeshGraphNet is worse on that run. The colour is the actuator stroke: the runs with the largest relative error tend to have a **short stroke**, so the true displacement is small and a few millimetres of error is a large percentage.
''')

md(r'''
Relative L2 error per split as bar charts, one per quantity (`post_processing/plot_error_bars.py`). Each model appears twice: trained on 1,000 runs (solid) and on 100 runs (`archive_small_100/`, light + hatched). Bar = mean, dot = median. The two experiments have different train / val / test sizes, so the shaded group on the right compares them on the **20 test runs they share** — the strictly fair comparison. `ux / uy / uz` are left out because the components a run does not push along are near zero, so their percentages are not informative.

![Displacement error per split](../figures/error_bars_disp.png)

![von Mises stress error per split](../figures/error_bars_stress.png)
''')

md(r'''
Error over time on the test runs, from the `error_displacement` field of the exported VTUs (plate nodes):
''')

code(r'''
fig, ax = plt.subplots(figsize=(8, 3.6))
steps = np.array(runs_info["steps"])
for tag in RUNS:
    curves = []
    for run in test_runs:
        frames = sorted(glob.glob(os.path.join(COMPARE_DIR, f"predict_{tag}", "test", run, "vtu", f"{run}_*.vtu")))
        curves.append([pyvista.read(f)["error_displacement"][pyvista.read(f)["node_type"] != 1].mean() * 1000 for f in frames])
    curves = np.array(curves)
    ax.plot(steps, curves.mean(0), label=f"{NAMES[tag]} (mean of {len(test_runs)} test runs)")
    ax.fill_between(steps, curves.min(0), curves.max(0), alpha=0.15)
ax.axvline(360, color="grey", ls=":", label="actuator turns around")
ax.set_xlabel("COMSOL step"); ax.set_ylabel("mean |pred - true| (mm)"); ax.set_title("test runs: plate position error over time")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
''')

md(r'''
### 4.2 R² scatter (test set, per plate node)

`post_processing/plot_r2_scatter.py --model <tag>`: every plate node of every predicted frame of every test run, as a 2D histogram (log colour scale). R² is computed on the displacement relative to t0, not on absolute coordinates.
''')

code(r'''
from IPython.display import Image, display
for tag in RUNS:
    r = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "post_processing", "plot_r2_scatter.py"), "--model", tag],
                       capture_output=True, text=True)
    print(r.stdout.strip() if r.returncode == 0 else r.stderr[-1500:])
    display(Image(filename=os.path.join(COMPARE_DIR, f"r2_scatter_{tag}.png"), width=900))
''')

md(r'''
### 4.3 Ground Truth | Prediction | Error animations

`post_processing/make_compare_gif.py --model <tag> --run <run>` reads the two VTU time series (COMSOL and prediction) and renders the outer surface of the mesh. Rows: displacement magnitude (mm) and von Mises stress (MPa). The error column is drawn on the true deformed shape with its own colour range.

**View (the same for every run):** z up, elevation 30°, azimuth −45° (matplotlib convention; camera on the +x / −y diagonal). The clamped nodes lie on the y_min end in almost every run, so the **fixed face is at the front left** and the free end towards the back right. Coordinates are drawn as they are, so runs pushed along +z show the actuator pushing upwards. `--elevation` / `--azimuth` change the view; `--flip_up_runs` rotates the +z runs 180° about x so they also press downwards (z then points down for those runs).
''')

code(r'''
GIF_DIR = os.path.join(PROJECT_DIR, "figures", "gifs")
# among the first 20 test runs (the ones that also were the small run's test set, GIFs in figures/gifs/):
# the run with the median GeoTransolver displacement error (a typical case)
shared = split_runs["test"][:20]
m = metrics["geotransolver"]; t = m[m.run.isin(shared)].sort_values("disp_error_pct")
SHOW_RUN = t.iloc[len(t) // 2].run
print("animation run:", SHOW_RUN, "| actuator stroke (cm):", gf[SHOW_RUN])
for tag in RUNS:
    out = os.path.join(GIF_DIR, f"{SHOW_RUN}_{tag}_true_pred_error.gif")
    if not os.path.exists(out):
        r = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "post_processing", "make_compare_gif.py"),
                            "--model", tag, "--run", SHOW_RUN], capture_output=True, text=True)
        print(r.stdout.strip() if r.returncode == 0 else r.stderr[-1500:])
    print(NAMES[tag])
    display(Image(filename=out))
''')

md(r'''
### 4.4 Full dataset vs. the first small run

The first run of this example used only 100 training runs (300 epochs); it is kept in `archive_small_100/`. Its 20 test runs are the first 20 records of `test.tfrecord`, which are also test runs of the full dataset (same record, different run name; mapped through `runs.json`). The cell below compares both trainings on exactly these 20 runs.
''')

code(r'''
ARCH = os.path.join(PROJECT_DIR, "archive_small_100")
small_runs = json.load(open(os.path.join(ARCH, "dataset_generation", "runs.json")))["runs"]
full_by_record = {(v["tfrecord"], v["record_index"]): r for r, v in runs_info["runs"].items()}
rows = []
for tag in RUNS:
    small = pd.read_csv(os.path.join(ARCH, "data_full", "compare_vtu", f"metrics_{tag}.csv"))
    small = small[(small.split == "test") & (small.run != "mean")]
    full = metrics[tag].set_index("run")
    same = [full_by_record[(small_runs[r]["tfrecord"], small_runs[r]["record_index"])] for r in small.run]
    for label, disp, stress in [("100 training runs", small.disp_error_pct, small.stress_vm_error_pct),
                                ("1000 training runs", full.loc[same, "disp_error_pct"], full.loc[same, "stress_vm_error_pct"])]:
        rows.append({"model": NAMES[tag], "training data": label, "disp error mean (%)": disp.mean(),
                     "disp error median (%)": disp.median(), "stress error mean (%)": stress.mean()})
print("Same 20 test runs (first 20 records of test.tfrecord):")
display(pd.DataFrame(rows).set_index(["model", "training data"]).round(1))
''')

# ---------------------------------------------------------------- Part 5: improvement experiments
md(r'''
## Part 5 — Improving the Model: One Change at a Time

The GeoTransolver above is the **baseline**. Improvements were then tried one at a time, following [`experiments/TRAINING_PLAN.md`](../experiments/TRAINING_PLAN.md); every step, command and result is in [`experiments/EXPERIMENT_LOG.md`](../experiments/EXPERIMENT_LOG.md). Rules:

- **One change at a time**, everything else as in the baseline (same architecture, 60 epochs).
- **Choose on validation, report on test**: whether a change is kept depends only on the 100 validation runs.
- All comparisons use the **final-epoch** checkpoint. The "best" checkpoint picked automatically by val/MSE turned out not to track the relative error (see the lessons below).
- Evaluation: `export_pred_vtu.py --no_vtu` (metrics only, about 1 minute per model), which also writes `summary_<model>.json` with the mean / median error and the pooled R² per split.

| ID | Change |
|---|---|
| G1 | use the checkpoint with the lowest val/MSE (no retraining) |
| G2 | 1,000 → 1,200 training runs (`train.tfrecord` holds 1,200) |
| G3 | per-node features: distance to the clamped nodes and to the actuator |
| G4 | output residual × actuator stroke length (the network learns "displacement / stroke") |
| G5 | hard constraints: clamped nodes fixed, actuator on its known trajectory (`rollout.GeoTransolverOneShotPlate`) |
| G6 | y-mirror augmentation (2,000 runs, 30 epochs = same number of steps) |
| G7 | dropout 0.1 + weight decay 1e-4 → 1e-2 |
| F1 | G2 + G3 + G4 + G5 |
| **F1b** | **F1 + G7 → final model** |
| M1 | MeshGraphNet: 15 → 30 message-passing steps, hidden 128 → 256 (7.7× parameters) |

The cell below reads every experiment's `summary_*.json`.
''')

code(r'''
EXP = os.path.join(PROJECT_DIR, "experiments")
EXPERIMENTS = [  # (id, summary file, model): all evaluated at the final epoch
    ("baseline", "baseline/summary_geotransolver.json", "GeoTransolver"),
    ("G2", "G2/epoch_60/summary_geotransolver.json", "GeoTransolver"),
    ("G3", "G3/epoch_60/summary_geotransolver.json", "GeoTransolver"),
    ("G4", "G4/epoch_60/summary_geotransolver.json", "GeoTransolver"),
    ("G5", "G5/epoch_60/summary_geotransolver.json", "GeoTransolver"),
    ("G6", "G6/summary_geotransolver.json", "GeoTransolver"),
    ("G7", "G7/summary_geotransolver.json", "GeoTransolver"),
    ("F1", "F1/summary_geotransolver.json", "GeoTransolver"),
    ("F1b (final)", "F1b/summary_geotransolver.json", "GeoTransolver"),
    ("baseline MGN", "baseline/summary_mgn.json", "MeshGraphNet"),
    ("M1", "M1/summary_mgn.json", "MeshGraphNet"),
]
rows = []
for eid, path, model in EXPERIMENTS:
    s = json.load(open(os.path.join(EXP, path)))["splits"]
    rows.append({"experiment": eid, "model": model,
                 "val disp %": s["val"]["disp"]["mean"], "val disp median %": s["val"]["disp"]["median"],
                 "val disp R2": s["val"]["disp"]["r2"], "val stress %": s["val"]["stress_vm"]["mean"],
                 "test disp %": s["test"]["disp"]["mean"], "test stress %": s["test"]["stress_vm"]["mean"]})
exp_table = pd.DataFrame(rows).set_index("experiment")
display(exp_table.round(3))
''')

md(r'''
Mean relative error per experiment (solid = validation, hatched = test, dashed line = baseline validation; `post_processing/plot_experiments.py`):

![Displacement error per experiment](../experiments/experiments_disp.png)

![von Mises stress error per experiment](../experiments/experiments_stress.png)
''')

md(r'''
### The final model (F1b)

F1b combines 1,200 training runs, the distance features, stroke scaling, hard constraints and regularization. Same architecture and number of epochs as the baseline. Its predictions are exported like the other models (`export_pred_vtu.py --run_dir experiments/F1b/outputs --tag geotransolver_final` → `data_full/compare_vtu/predict_geotransolver_final/`).
''')

code(r'''
final = json.load(open(os.path.join(COMPARE_DIR, "summary_geotransolver_final.json")))
base = json.load(open(os.path.join(EXP, "baseline", "summary_geotransolver.json")))
cmp_rows = []
for split in ["val", "test"]:
    for name, s in [("baseline", base), ("final (F1b)", final)]:
        e = s["splits"][split]
        cmp_rows.append({"split": split, "model": name,
                         "disp mean %": e["disp"]["mean"], "disp median %": e["disp"]["median"], "disp R2": e["disp"]["r2"],
                         "stress mean %": e["stress_vm"]["mean"], "stress R2": e["stress_vm"]["r2"]})
display(pd.DataFrame(cmp_rows).set_index(["split", "model"]).round(3))
print("final checkpoint:", final["checkpoint"])
''')

md(r'''
Validation displacement error drops by 3.5 points (15% relative), test median from 14.6% to 11.0%, test stress from 29.6% to 25.5%. The test displacement R² is slightly lower than the baseline's: pooled R² is dominated by the few largest-deformation runs, and the largest one (`run1195`, 596 mm) is still underpredicted.

![R² scatter, final GeoTransolver, test set](../figures/r2_scatter_test_geotransolver_final.png)
''')

code(r'''
out = os.path.join(GIF_DIR, f"{SHOW_RUN}_geotransolver_final_true_pred_error.gif")
if not os.path.exists(out):
    r = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "post_processing", "make_compare_gif.py"),
                        "--model", "geotransolver_final", "--run", SHOW_RUN], capture_output=True, text=True)
    print(r.stdout.strip() if r.returncode == 0 else r.stderr[-1500:])
print("GeoTransolver final (F1b), run", SHOW_RUN)
display(Image(filename=out))
''')

md(r'''
### Lessons

1. Each single change helped only 0.4–1.4 points, but **combined they roughly add up** (F1b: −3.5 points).
2. **Picking the checkpoint by val/MSE is unreliable**: val/MSE mixes normalized position and stress over all nodes and frames, and does not track the per-run relative error (G1, G5; it also caused G4 to be misjudged at first).
3. **Geometric augmentation must stay inside the test distribution**: the plates all lie at y = 0–0.5 m; mirroring about y = 0 put the copies where no test plate ever is, and doubled the normalized y spread (G6). Mirroring about the plate midline would be the right way.
4. **MeshGraphNet is limited by its architecture, not its size** (M1): 7.7× the parameters and twice the message passing did not help validation or test.
5. Every setting was trained once (no repeated seeds); differences of about 0.5 points may be noise.
''')

# ---------------------------------------------------------------- Part 6
md(r'''
## Part 6 — Summary

```
deforming_plate_surrogate/
├── dataset_generation/
│   ├── raw/                          partial tfrecords + meta.json            (Part 2.1)
│   ├── tfrecord_io.py, convert_to_vtp.py                                      (Part 2.3)
│   ├── global_features.json          actuator stroke per run
│   └── runs.json                     run -> split, source record, steps
├── conf/deforming_plate_geotransolver.yaml, deforming_plate_mgn.yaml           (Part 3)
├── data_full/
│   ├── vtk/{train,val,test}/runN.vtp                                          (Part 2.3)
│   └── compare_vtu/
│       ├── comsol/<split>/runN/                  ground truth VTU             (Part 2.4)
│       ├── predict_geotransolver/<split>/runN/   prediction VTU               (Part 4.1)
│       ├── predict_mgn/<split>/runN/
│       ├── predict_geotransolver_final/<split>/runN/   final GeoTransolver (Part 5)
│       ├── metrics_geotransolver.csv, metrics_mgn.csv
│       └── r2_scatter_geotransolver.png, r2_scatter_mgn.png                   (Part 4.2)
├── outputs_geotransolver/, outputs_mgn/          checkpoints, stats, TensorBoard, train.log
├── figures/gifs/                                 Ground Truth | Prediction | Error animations (Part 4.3)
├── post_processing/   export_vtu.py, export_pred_vtu.py, plot_r2_scatter.py, make_compare_gif.py
├── third_party/torch_scatter_shim/               pure-PyTorch torch_scatter replacement
├── archive_small_100/                            first run: 100 / 5 / 20 runs, 300 epochs (Part 4.4)
├── experiments/                                  improvement experiments: plan, log, outputs; F1b = final model (Part 5)
└── DEFORMING_PLATE_REPRODUCTION.md
```

### The whole pipeline in one picture

![Deforming plate pipeline: from DeepMind tfrecords to a one-shot surrogate](../figures/pipeline_overview.png)

Read from top to bottom. Steps 1 to 7 on the left are the main chain, from the DeepMind tfrecords to the final GeoTransolver (F1b). The boxes on the right are the side branches: the per-run global features, the MeshGraphNet trained on the same data, the ground truth for ParaView, the first small run (`archive_small_100/`), and the larger MeshGraphNet (M1). Every box names its script, its output, and the section of this notebook. Everything runs in the Windows `.venv`; no WSL is needed because the data comes from COMSOL already. The figure is drawn by `figures/make_pipeline_diagram.py`.
''')

nb = new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.12.10"}}
nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f"wrote {len(cells)} cells to {OUT}")
