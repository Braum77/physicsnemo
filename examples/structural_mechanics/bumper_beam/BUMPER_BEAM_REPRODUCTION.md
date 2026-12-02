# Bumper Beam Crash Surrogate Model: Reproduction Guide from Scratch

This document describes how to reproduce the `examples/structural_mechanics/bumper_beam` GeoTransolver bumper beam crash surrogate example on **Windows + WSL2** using only open-source tools — from generating the CAE simulation data to training a neural-network surrogate that can stand in for an LS-DYNA/OpenRadioss crash simulation.

Everything uses open-source tools (**OpenRadioss** instead of LS-DYNA); no commercial CAE license is required.

## Pipeline Overview

```
DoE parameter table (generate_dataset.py)
   -> OpenRadioss solver (starter + engine)      -> ANIM/d3plot/T01 (one per run)
   -> anim_to_vtk + vortex_radioss                -> d3plot (LS-DYNA-compatible format)
   -> PhysicsNeMo-Curator ETL                     -> .vtp (one per run, with per-time-step displacement)
   -> vtp_reader.Reader + CrashPointCloudDataset   -> SimSample (x, y, global_features)
   -> rollout.GeoTransolverOneShot                 -> [N, 50, Fo] predicted trajectories
   -> inference.py + post_processing/              -> animations, error curves
```

135 simulations (5 geometry scalings × 3 impact velocities × 3 thicknesses × 1 wall diameter × 3 wall positions), split 121 / 5 / 9 into train / val / test, following the dataset size convention of the original `bumper_geotransolver_oneshot.yaml` example.

---

## Prerequisites

| Item | Version / source |
|---|---|
| Windows | 10/11 with WSL2 enabled |
| WSL distribution | Ubuntu 24.04 |
| OpenRadioss | Official build from [OpenRadioss](https://github.com/OpenRadioss/OpenRadioss) (GFortran Linux build: `starter_linux64_gf` / `engine_linux64_gf` / `anim_to_vtk_linux64_gf`) |
| PhysicsNeMo | Local source checkout (**do not** use the `pip install nvidia-physicsnemo` release; see the pitfalls below) |
| PhysicsNeMo-Curator | Git tag **`PNM-25.11-Compatible`** (the main branch has been refactored and is incompatible; see below) |
| Vortex-Radioss | Installed from source at [Vortex-CAE/Vortex-Radioss](https://github.com/Vortex-CAE/Vortex-Radioss) (not available on PyPI) |
| GPU | CUDA-capable GPU (verified here with 8 GB VRAM) |
| Kit-CAE + Visual Studio 2022 C++ Build Tools | **Optional, only for Part 10** (interactive surrogate). See 1.5 |

**Why two separate Python environments?** OpenRadioss executables are only available as Linux ELF binaries, so they must run inside WSL; PhysicsNeMo training uses CUDA and is easiest to run in native Windows Python (with a CUDA build of PyTorch). Therefore:

- **WSL venv** (`/opt/radioss_venv`): runs the OpenRadioss batch simulations + PhysicsNeMo-Curator ETL
- **Windows venv** (`.venv` in the PhysicsNeMo repo root): runs training/inference

---

## Part 1 — Environment Setup

### 1.1 WSL2 + OpenRadioss

```powershell
wsl --install -d Ubuntu-24.04   # if not already installed
```

Inside WSL:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip
python3 -m venv /opt/radioss_venv
source /opt/radioss_venv/bin/activate
pip install --upgrade pip
```

Put the official OpenRadioss build somewhere such as `C:\code\2-cae\OpenRadioss` (in WSL: `/mnt/c/code/2-cae/OpenRadioss`) and confirm these executables exist:

```
OpenRadioss/exec/starter_linux64_gf
OpenRadioss/exec/engine_linux64_gf
OpenRadioss/exec/anim_to_vtk_linux64_gf
```

### 1.2 Vortex-Radioss (ANIM → d3plot converter)

There is no `vortex-radioss` package on PyPI; it must be installed from the GitHub source:

```bash
source /opt/radioss_venv/bin/activate
pip install lasso-python          # required dependency (LS-DYNA d3plot read/write)
cd /tmp
git clone https://github.com/Vortex-CAE/Vortex-Radioss.git
cd Vortex-Radioss
pip install -e .
python -c "from vortex_radioss.animtod3plot.Anim_to_D3plot import readAndConvert; print('OK')"
```

### 1.3 PhysicsNeMo-Curator (**use the tag, not main**)

> **Important pitfall**: Curator's main branch has refactored the crash ETL into `examples/cae/crashsim/` (argparse CLI, Zarr-only output, different fields), which is completely incompatible with the `physicsnemo-curator-etl --config-name=crash_etl` interface described in the `physicsnemo` repo's crash example docs. Use the historical tag `PNM-25.11-Compatible`:

```bash
cd /opt
git clone https://github.com/NVIDIA/physicsnemo-curator.git
cd physicsnemo-curator
git checkout PNM-25.11-Compatible
source /opt/radioss_venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Confirm that `examples/structural_mechanics/crash/config/crash_etl.yaml` exists under this tag (the main branch does not have this path).

### 1.4 PhysicsNeMo (**editable install required, not the pip release**)

> **Important pitfall**: `pip install nvidia-physicsnemo` installs the official release (e.g. 2.2.1), which is older than the local source. Its `GeoTransolver` class lacks newer arguments such as `activation_checkpointing`, and training fails immediately with `TypeError: GeoTransolver.__init__() got an unexpected keyword argument 'activation_checkpointing'`. You must do an **editable install** from the PhysicsNeMo repo root:

```powershell
cd C:\code\2-cae\physicsnemo          # PhysicsNeMo repo root
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e . --no-deps
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130  # adjust for your CUDA version
.venv\Scripts\python.exe -m pip install hydra-core omegaconf pyvista tabulate tensorboard torchinfo imageio
```

Verify that the editable install is in effect (test from the **bumper beam example directory**, not the repo root — otherwise Python picks up the `physicsnemo/` folder in the current directory as the package and you get a false positive):

```powershell
cd "C:\code\2-cae\physicsnemo\examples\structural_mechanics\bumper_beam"
..\..\..\.venv\Scripts\python.exe -c "import physicsnemo.models.geotransolver.geotransolver as g; print(g.__file__)"
# Should print the local source path, not a copy under .venv\Lib\site-packages\...
```

### 1.5 (Optional) Kit-CAE — only for Part 10

Parts 2–9 do not need it. [Kit-CAE](https://github.com/NVIDIA-Omniverse/kit-cae) (NVIDIA Omniverse app for CAE data) is only used for the interactive surrogate in Part 10: DOE sliders, live geometry and inference in a 3D viewport. Skip this step if you only need the training pipeline.

What it needs, so you can plan for it:

- **Visual Studio 2022 (or 2019) with the C++ workload.** Kit-CAE compiles C++ USD schemas during its build. The Build Tools are enough (3.4 GB) and install unattended with winget.
- **About 8 GB of disk** in total: Build Tools 3.4 GB, plus the Kit SDK download cache 4.1 GB (`C:\packman-repo`), plus the build output 0.55 GB.
- **Time**: the first build takes 30–60 minutes (Kit SDK download), and the first launch takes about 5 minutes (RTX shader compilation).
- **An RTX GPU with at least 8 GB.**
- **The trained model from Part 9** (`outputs_geotransolver/`), which is used for inference. Install Kit-CAE any time, but the tool only works after Part 9.

Step-by-step installation, build and launch: **Part 10.3**.

---

## Part 2 — Generating the CAE Dataset (OpenRadioss DoE)

The model (`Bumper_Beam_AP_meshed`) is the official OpenRadioss Bumper Beam example. Its unit system is **kg-mm-ms**, so stress is in GPa and velocity in mm/ms.

> The original download page, the [Bumper Beam wiki](https://openradioss.atlassian.net/wiki/spaces/OPENRADIOSS/pages/11075585/Bumper+Beam), is no longer available: the OpenRadioss Confluence space has been locked. Both input decks are included with this example, so no download is needed.

### 2.1 Input decks

Both decks are in `dataset_generation/templates/`:

| File | Role |
|---|---|
| `Bumper_Beam_AP_meshed_0000.rad` | Starter deck: geometry, materials |
| `Bumper_Beam_AP_meshed_0001.rad` | Engine deck: run control and output |

See [INPUT_DECKS.md](INPUT_DECKS.md) for what each deck contains and which keywords the DoE changes.

The engine deck has been changed from the official example to write ANIM output:

> **Important pitfall**: an engine deck that only contains `/H3D/DT` (for visualization) does **not** produce the ASCII ANIM files (`*A001`, `*A002`, ...) that `anim_to_vtk` needs, and the rest of the pipeline breaks. The deck must use `/ANIM/DT`. Keep this in mind if you replace the provided deck with your own:

```
# _0001.rad (engine deck)
/RUN/Bumper_Beam_AP_meshed/0/
                 100
/VERS/2022
/ANIM/DT
#   TSTART     TFREQ
0.000000 2.000000
/ANIM/SHELL/VONM
/ANIM/SHELL/EPSP
/DT/NODA/CST/0
0.9 0.001
/PRINT/-100/55
/TFILE/0
#            dT_HIS
0.100000
```

`TFREQ=2.0` (ms) with a 100 ms total simulation time produces **51 output time points** (t = 0, 2, 4, ..., 100 ms), matching `num_time_steps: 51`. `/ANIM/SHELL/VONM` and `/ANIM/SHELL/EPSP` additionally output von Mises stress and plastic strain (used later for the stress/strain extension).

### 2.2 Generate the DoE parameter combinations

```bash
cd "physicsnemo/examples/structural_mechanics/bumper_beam/dataset_generation"
source /opt/radioss_venv/bin/activate
python generate_dataset.py
```

Default `DEFAULT_EXPERIMENT_SETUP` (at the bottom of `generate_dataset.py`):

| Parameter | Values | Count |
|---|---|---|
| Geometry scaling (sx,sy,sz) | (1,1,1) (1,0.5,1) (1,1,0.5) (1,2,1) (1,1,2) | 5 |
| Impact velocity vx (mm/ms) | -5, -3, -7 | 3 |
| Thickness scale | 1.0, 0.7, 1.3 | 3 |
| Wall diameter (mm) | 254 | 1 |
| Wall position y (mm) | 0, 120, 240 | 3 |

5×3×3×1×3 = **135 runs**. This creates `dataset/run1/` – `dataset/run135/`, each containing a mutated `_0000.rad`, a copied `_0001.rad`, and `runN.json`, plus `dataset/summary.json` (a record of all parameters).

For how each keyword in `_0000.rad` is modified, see [DECK_MODIFICATION.md](DECK_MODIFICATION.md).

### 2.3 Run the simulations in batch

```bash
export OPENRADIOSS_ROOT=/mnt/c/code/2-cae/OpenRadioss
export MAX_PARALLEL_JOBS=5      # see "Choosing the parallelism" below
export OMP_NUM_THREADS=2
python run_simulations.py
```

Each run executes in order: `starter` → `engine` → `anim_to_vtk` (converts each ANIM frame to .vtk) → `vortex_radioss.Anim_to_D3plot` (converts to d3plot).

**Choosing the parallelism**: don't instinctively set it to the number of CPU cores. In testing, 6-way and 5-way parallelism gave almost the same total throughput (~0.0038 runs/sec), meaning the system saturates at around 5–6 concurrent runs (likely a memory-bandwidth or WSL filesystem bottleneck rather than simply CPU thread count) — blindly increasing parallelism won't make it faster. In practice: first time a single run (about 450 s/run with nt=2 on the machine used here), then start with `MAX_PARALLEL_JOBS = physical cores / OMP_NUM_THREADS`, watch for oversubscription, and adjust. All 135 runs take about **8–10 hours** on the machine used here.

**Resuming after interruption**: this is a background job that runs for hours and can be interrupted by a reboot at any time (Windows Update, manual restart) — the WSL2 VM does not resume automatically after a reboot. Recovery procedure:

```bash
# 1. Move fully completed runs (NORMAL TERMINATION + d3plot conversion done) to a backup folder
mkdir -p dataset_done
for d in dataset/run*/; do
  name=$(basename "$d")
  if grep -q 'NORMAL TERMINATION' "$d/engine.log" 2>/dev/null && [ -f "$d/Bumper_Beam_AP_meshed.d3plot" ]; then
    mv "$d" "dataset_done/$name"
  fi
done

# 2. Reset the remaining partially completed / not-started runs to a clean state (keep only the 3 original files)
for d in dataset/run*/; do
  name=$(basename "$d")
  find "$d" -type f ! -name 'Bumper_Beam_AP_meshed_0000.rad' \
              ! -name 'Bumper_Beam_AP_meshed_0001.rad' \
              ! -name "${name}.json" -delete
done

# 3. Restart the batch (only processes runs under dataset/ that haven't finished)
python run_simulations.py

# 4. When everything is done, merge dataset_done/ back into dataset/
for d in dataset_done/run*/; do mv "$d" "dataset/$(basename "$d")"; done
```

> **Another pitfall**: if you accidentally start `run_simulations.py` twice on the same set of run folders (e.g. rerunning because you thought the first launch failed, when it was actually running fine in the background — obtaining a background PID with `$!` from Windows/PowerShell can silently fail in some shell-translation scenarios), the two processes will race to write to the **same** first-scanned run folders (`ThreadPoolExecutor` scans in lexicographic order, so two processes started at nearly the same time pick exactly the same first runs), overwriting each other's logs/restart files and corrupting the data. After starting the batch, always check with `ps aux | grep run_simulations.py` that there is **only one** process.

### 2.4 Restructure into the format Curator expects

```bash
# Rename <BASE>.d3plot* to d3plot, d3plot01, ...
python common/rename_d3plot.py --dataset-dir ./dataset --base-name Bumper_Beam_AP_meshed  # common/ is copied locally into dataset_generation/

# summary.json -> global_features.json (per-run global parameters for training)
python restructure_global_features.py --input ./dataset/summary.json --output ./global_features.json
```

Example `global_features.json` contents:

```json
{
  "run1": {
    "geo_scale_x": 1.0, "geo_scale_y": 1.0, "geo_scale_z": 1.0,
    "velocity_x": -5.0, "velocity_y": 0.0, "velocity_z": 0.0,
    "thickness_scale": 1.0,
    "rwall_diameter": 254.0,
    "rwall_origin_x": -170.0, "rwall_origin_y": 0.0, "rwall_origin_z": 0.0
  }
}
```

**How these DoE parameters enter the model** — GeoTransolver's inputs and outputs, which ones are compressed into a shared context, and which are kept per node:

![GeoTransolver inputs and outputs for the bumper beam](figures/geotransolver_io.png)

| | Shape | Compressed? |
|---|---|---|
| **Node coordinates (t0)** | `[13675, 3]` | **Used in both paths**: (1) as geometry, compressed into the context together with the other information; (2) **one token per node, uncompressed**, carried all the way to the output |
| **Global parameters** | `[1, 3]`: `velocity_x`, `thickness_scale`, `rwall_origin_y` | Compressed into the context |
| **Context C** | `[8 heads, 128 slices, D]` | The compressed result: fixed size, **independent of the node count**, built once and shared by all 6 layers |
| **Output** | `[13675, 50, Fo]` | One trajectory per node (50 future time steps, 2–100 ms) |

- **Compressed (orange)**: information describing "this whole run" — geometry, impact velocity, thickness, wall position — is compressed into a single fixed-size context regardless of how many nodes the mesh has, and every node reads from it (cross-attention).
- **Not compressed (blue)**: each node's own coordinates. The model predicts a trajectory for **each** of the 13,675 nodes, so node tokens must stay one per node and cannot be merged.
- **Geometry scaling (`geo_scale_*`) is not fed as a separate parameter**: it directly changes the mesh coordinates, so the model sees it through the node coordinates. The other fields in `global_features.json` (`velocity_y/z`, `rwall_diameter`, `rwall_origin_x/z`) are constant in this DoE and don't need to be fed.
- **Output `Fo`**: displacement-only model `Fo = 3` (position x, y, z); stress/strain model `Fo = 5` (position + `effective_plastic_strain` + `stress_vm`, see Part 6). The position output is a residual added to the t0 coordinates.

---

## Part 3 — Curator ETL: d3plot → VTP

```bash
cd /opt/physicsnemo-curator/examples/structural_mechanics/crash
source /opt/radioss_venv/bin/activate
python run_etl.py --config-name=crash_etl \
    serialization_format=vtp \
    etl.source.input_dir=/path/to/bumper_beam/dataset_generation/dataset \
    serialization_format.sink.output_dir=/path/to/bumper_full_vtp \
    serialization_format.sink.time_step=0.002 \
    etl.processing.num_processes=4
```

- `serialization_format.sink.time_step=0.002`: matches our ANIM output interval of 2 ms, so the `displacement_t0.000, displacement_t0.002, ...` labels in the VTP reflect the correct physical time (this parameter is only a numeric label; Curator does not read the simulation's actual time, so a wrong value won't raise an error — the labels will just be wrong. Make sure it matches).
- Converting all 135 runs takes about **44 seconds** on the machine used here.
- Warnings about missing `.k` files (LS-DYNA thickness definitions) are expected — OpenRadioss uses the `.rad` format with no corresponding `.k` file, so thickness falls back to 0 (our config doesn't use thickness as a static feature, so training is unaffected).

### 3.1 Split into train / val / test

Curator's `.vtp` files go in `data_full/vtk/` (`data_full/compare_vtu/` is reserved for ParaView VTUs, see 3.2):

```bash
mkdir -p data_full/vtk/train data_full/vtk/val data_full/vtk/test
i=0
for f in $(ls /path/to/bumper_full_vtp/*.vtp | sort); do
  i=$((i+1))
  if [ "$i" -le 121 ]; then cp "$f" data_full/vtk/train/
  elif [ "$i" -le 126 ]; then cp "$f" data_full/vtk/val/
  else cp "$f" data_full/vtk/test/
  fi
done
```

`ls | sort` sorts as strings (`run1, run10, run100, ...`), so the test set is `run91` – `run99`.

### 3.2 Export VTUs for ParaView (OpenRadioss ground truth)

Each Curator `.vtp` packs the entire trajectory into one file, which is awkward to view in ParaView. `post_processing/export_vtu.py` splits each run into one `.vtu` per time step (mesh moved to the deformed position) and writes a `.pvd` so ParaView opens it as a time series:

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\export_vtu.py      # 135 runs: ~45 s, 4.2 GB; existing outputs are skipped
```

```
data_full/compare_vtu/openradioss/<split>/runN/runN.pvd              <- open this in ParaView
data_full/compare_vtu/openradioss/<split>/runN/vtu/runN_000.vtu ... runN_050.vtu
```

Fields: point data `displacement` (vector relative to t0), `thickness` (all zeros, see the `.k` note above); cell data `stress_vm`, `effective_plastic_strain` (only present after the Part 6 injection).

---

## Part 4 — Training

### 4.1 Experiment config

Use `conf/bumper_openradioss_oneshot.yaml` in the example directory (already written for this guide: a copy of `bumper_geotransolver_oneshot.yaml` with adjusted paths and Windows-compatible settings):

```yaml
defaults:
  - reader: vtp
  - datapipe: point_cloud
  - model: geotransolver_one_shot
  - training: default
  - inference: default
  - _self_

training:
  raw_data_dir: ???
  raw_data_dir_validation: ???
  global_features_filepath: ???
  optimizer: muon
  num_time_steps: 51
  num_training_samples: ???
  num_validation_samples: ???
  num_dataloader_workers: 0   # must be 0 on Windows, see pitfall below

datapipe:
  static_features: []
  dynamic_targets: []          # see the stress/strain extension section below; train displacement only by default
  global_features:
    - velocity_x
    - thickness_scale
    - rwall_origin_y

model:
  functional_dim: 3
  out_dim: 150                 # (num_time_steps-1) * Fo, Fo=3 (displacement only)
  global_dim: 3
```

### 4.2 Start training

```powershell
cd "C:\code\2-cae\physicsnemo\examples\structural_mechanics\bumper_beam"
..\..\..\.venv\Scripts\python.exe train.py --config-name=bumper_openradioss_oneshot `
  training.raw_data_dir=<abs path>/data_full/vtk/train `
  training.raw_data_dir_validation=<abs path>/data_full/vtk/val `
  training.global_features_filepath=<abs path>/global_features.json `
  training.num_training_samples=121 `
  training.num_validation_samples=5 `
  training.epochs=1500 `
  training.validation_freq=25 `
  training.save_checkpoint_freq=100 `
  inference.raw_data_dir_test=<abs path>/data_full/vtk/test
```

> **Pitfall 1 — always use absolute paths**: `hydra: job: chdir: True` in the config makes the program switch to `./outputs/` before running, so any relative path (such as `./data_full/vtk/train`) is resolved against the **new** cwd and fails with "No .vtp files found". Pass absolute paths for all `raw_data_dir`-style parameters.

> **Pitfall 2 — `num_dataloader_workers` must be 0 on Windows**: the dataset internally uses a closure/lambda to build `SimSample`. Windows `multiprocessing` uses `spawn` to start worker processes, which requires pickling the entire dataset object; lambdas can't be pickled, so you get `AttributeError: Can't get local object '...<lambda>'`. Setting `num_dataloader_workers=0` (load data in the main process) avoids this entirely. The cost is single-threaded data loading, but this dataset is small so the impact is minor. Linux doesn't have this limitation, so you can raise it there for speed.

> **Pitfall 3 — backtick line continuation in multi-line PowerShell commands**: PowerShell uses a single backtick `` ` `` for line continuation, and it must be the **last character** on the line (no trailing whitespace). Using four backticks in a row, or a backtick followed by a space, blows up into a pile of `CommandNotFoundException` errors (PowerShell runs each following line as a separate command). The safe approach: write the whole command on **one line**, or put the arguments in an array and splat them (`$args = @(...); & $PY train.py @args`) rather than hand-assembling continuation characters.

Training speed reference (GeoTransolver, 121 training samples, batch_size=1, RTX GPU with 8 GB VRAM): about **20 s/epoch** (GPU utilization ~70%; it isn't saturated because batch_size=1 incurs Python/data-loading overhead. This is a current pipeline limitation, and the README TODO also mentions "support batch_size>1").

### 4.3 Monitoring with TensorBoard

```powershell
..\..\..\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs\tensorboard_logs --port 6006
```

Open http://localhost:6006/ to see the loss / validation MSE curves.

At every validation step (`training.validation_freq`), `train.py` also renders the **last time step of the first validation run** as a three-column Ground Truth / Prediction / Error comparison (rows: displacement, plus each dynamic target in the config) and writes it to TensorBoard's **Images** tab (tag `val/true_pred_error_<run>`), so you can see what the model produces without waiting for training to finish. It uses the same PyVista renderer as the 5.2 animations. Set `training.log_val_image=False` to disable it; rendering failures only log a warning and do not interrupt training.

### 4.4 (Removed) Live comparison animations during training

There used to be a `post_processing/live_gif_watcher.py` here that polled the checkpoint directory and called `inference.py` on a single test run to produce True/Predict animations. It turned out to be **completely redundant** — with the TensorBoard Images tab from 4.3, `train.py` automatically renders the Ground Truth / Prediction / Error comparison at every validation step, without launching a separate monitoring process that competes with `train.py` for write access to `outputs/launch.log` (the `PermissionError` pitfall previously recorded here). The script has been deleted; TensorBoard alone is enough.

### 4.5 When to stop training

At this data scale (121 runs) and this model size, the validation MSE in practice converges to a plateau within a few hundred epochs (in this case: displacement-only training converged to MSE ~0.002 in about 200 epochs; with stress/strain added it plateaued around 600–900 epochs). Decide on early stopping while watching TensorBoard / the live images rather than waiting for `training.epochs` to complete — running the full 5000 epochs is usually a waste of time, especially at this data scale.

---

## Part 5 — Inference and Visualization

### 5.1 Run inference

```powershell
..\..\..\.venv\Scripts\python.exe inference.py --config-name=bumper_openradioss_oneshot `
  training.raw_data_dir=<...>/data_full/vtk/train `
  training.raw_data_dir_validation=<...>/data_full/vtk/val `
  training.global_features_filepath=<...>/global_features.json `
  training.num_training_samples=121 `
  training.num_validation_samples=5 `
  training.num_dataloader_workers=0 `
  training.ckpt_path=./checkpoints `
  inference.raw_data_dir_test=<...>/data_full/vtk/test
```

Outputs are written to `outputs/predicted_vtps/rank0/<run_name>/frame_XXX_pred.vtp` and `outputs/exact_vtps/rank0/<run_name>/frame_XXX_exact.vtp`.

> **Pitfall — no symlink permission on Windows**: `inference.py` originally used `os.symlink()` to link a single run's VTP into a temporary folder. Without Developer Mode or administrator rights, Windows raises `OSError: [WinError 1314] A required privilege is not held by the client`. The `inference.py` in this example adds a fallback: if the symlink fails, it uses `shutil.copy2()` instead.

### 5.2 True / Predicted / Error animations

`post_processing/make_true_pred_error_gif.py` renders directly with PyVista (much cleaner than matplotlib `plot_trisurf`), with a jet colormap and a fixed isometric view. Each row is a physical quantity (displacement, von Mises stress, plastic strain), and the three columns are **Ground Truth | Prediction | Error**: the rightmost error column is drawn on the ground-truth deformed shape. For displacement it shows the position error `|x_pred - x_true|` (mm); for stress/strain it shows `abs(pred - true)`. Each color range is independent (0 to the maximum error over all time steps):

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\make_true_pred_error_gif.py `
  --exact_dir outputs\exact_vtps\rank0\run91 `
  --pred_dir outputs\predicted_vtps\rank0\run91 `
  --reference_vtp data_full\vtk\test\run91.vtp `
  --output_gif outputs\run91_true_pred.gif
```

See [Part 7.3](#73-true--pred--error-animation-test-run91) for animations and a comparison of the two models.

The default camera is `iso` (isometric, with `reset_camera()` automatically framing the whole bumper beam). Use `--camera xy|xz|yz` to switch to orthographic axis views, but note that this model's long axis is Y: the `yz` view shows a long side-on strip and the `xz` view shows a tiny end face — not every angle shows the deformation clearly, and `iso` is usually easiest to read.

`post_processing/per_field_mse.py` computes separate MSEs for displacement and each dynamic target from the `difference` / `diff_<field>` fields in the exact VTPs. This shows each quantity's convergence more clearly than the single combined MSE in the training log.

### 5.3 Export GeoTransolver predictions as VTU

`post_processing/export_pred_vtu.py` runs inference with a trained checkpoint on **all** 135 runs (train/val/test) and writes VTUs with exactly the same structure and time-step numbering as the ground truth in 3.2, so you can open the ground truth and prediction for the same run side by side in ParaView:

```powershell
# Stress model (default checkpoints_stress epoch 1500) -> compare_vtu/predict/ + metrics.csv
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py

# Displacement-only model (checkpoints_full epoch 200) -> compare_vtu/predict_disponly/ + metrics_disponly.csv
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py `
  --ckpt outputs\checkpoints_full\GeoTransolverOneShot.0.200.mdlus `
  --out_dir data_full\compare_vtu\predict_disponly `
  --metrics data_full\compare_vtu\metrics_disponly.csv
```

```
data_full/compare_vtu/predict/<split>/runN/runN.pvd
data_full/compare_vtu/predict/<split>/runN/vtu/runN_000.vtu ... runN_050.vtu
data_full/compare_vtu/metrics.csv        # per-run disp / ux / uy / uz / effective_plastic_strain / stress_vm error (%); last rows are train/val/test/all averages
data_full/compare_vtu/predict/checkpoint.txt     # which checkpoint produced these
data_full/compare_vtu/predict_disponly/...       # displacement-only model, same structure (no stress/strain fields)
data_full/compare_vtu/metrics_disponly.csv       # displacement-only model's disp / ux / uy / uz error (%)
data_full/compare_vtu/r2_scatter_per_node.png            # test per-node true vs pred + R² (stress model)
data_full/compare_vtu/r2_scatter_per_node_disponly.png   # same (displacement-only model, displacement only)
data_full/compare_vtu/r2_scatter_per_node*_last.png      # same, final time step only (--last_frame)
```

`r2_scatter_*.png` is produced by `post_processing/plot_r2_scatter.py` (`--predict_dir` selects the prediction folder, `--fields` selects fields). R² is computed over all test nodes and all 50 predicted time steps (`--last_frame` uses only the final time step), with displacement relative to t0 — **do not compute R² on absolute coordinates**: the beam is 2 m long, so even a "no deformation at all" prediction gets R² ≈ 0.9999 on absolute coordinates.

- Frame 000 is the undeformed input geometry; the model predicts frames 001–050.
- The errors in `metrics.csv` are **relative L2 errors (%)**: `100 × ‖pred − true‖₂ / ‖true‖₂`, computed jointly over all nodes and all 50 predicted time steps of a run. `disp` is the displacement vector relative to t0 (all three components together), and `ux/uy/uz` are its components. `effective_plastic_strain` (OpenRadioss `/ANIM/SHELL/EPSP`) and `stress_vm` (von Mises stress, `/ANIM/SHELL/VONM`) keep the names used in the dataset `dynamic_targets` and VTU fields. Rows with `run = mean` are averages per split (train / val / test) and over all runs. The impact direction is x, so the ground-truth `uy` and `uz` are small and the same few mm of error becomes a very large percentage.
- Point data: `displacement`, `error_displacement` (`|pred - true|`, mm); the stress model additionally has `stress_vm`, `effective_plastic_strain`, `error_stress_vm`, `error_effective_plastic_strain` (pred - true).
- Whether the model is displacement-only or includes stress/strain is determined by reading `out_dim` from `args.json` inside the `.mdlus`; no config needs to be specified. The output matches `inference.py` point for point.
- At inference time the dataset is loaded with `split="validation"` so it uses the training statistics in `outputs/stats/` — using `split="train"` would recompute and **overwrite** the normalization statistics used for training.

---

## Part 6 — (Advanced) Predicting Stress and Plastic Strain Too: Data Pipeline Done, Accuracy Unresolved

### 6.1 Where the data comes from

Curator's (`PNM-25.11-Compatible`) `CrashD3PlotDataSource` only reads node coordinates/displacements/thickness/connectivity from the d3plot and does **not** read stress or strain — even though our engine deck outputs `/ANIM/SHELL/VONM` and `/ANIM/SHELL/EPSP`, these two fields are dropped during `vortex_radioss`'s ANIM→d3plot conversion (they become all-zero `element_shell_unknown_variables`).

The good news: **both fields are intact in the `.vtk` files produced by `anim_to_vtk`** (`run_simulations.py` already generates these files; they just weren't wired into the training data). The field names are `2DELEM_Von_Mises` (CELL_DATA) and `2DELEM_Plastic_Strain` (CELL_DATA).

### 6.2 How to wire them in

`vtp_reader.py` already has built-in support for reading cell-data fields named `cell_stress_vm_t{time}` / `cell_effective_plastic_strain_t{time}` (it automatically converts them to node data with `cell_data_to_point_data()` and strips the `cell_` prefix). So all that's needed is to map `2DELEM_Von_Mises`/`2DELEM_Plastic_Strain` from the `.vtk` onto the Curator VTP mesh via `ELEMENT_ID` and write them back as new cell-data fields — **no changes to the reader or datapipe code at all**.

Mapping procedure (the `.vtk` cell order differs from the d3plot element order, and the `.vtk` mixes shell and beam elements):

1. Read `element_shell_ids` (the authoritative shell element order) with `lasso.dyna.D3plot`.
2. Read the `.vtk` with pyvista and select cells with `celltype in [TRIANGLE, QUAD]` whose `ELEMENT_ID` is in the shell id set — this filter yields a **clean one-to-one mapping** (verified in this case: 13626 shell ids, exactly 13626 cells after filtering, no duplicates or gaps; beam elements and a few reference geometry ids are filtered out).
3. Reorder the stress/strain values to follow `element_shell_ids` and write them as new cell-data arrays into the Curator VTP.

```python
# Core logic in post_processing/... (full version: dataset_generation/templates/_inject_stress_strain.py)
is_2d = np.isin(ctypes, [VTK_TRIANGLE, VTK_QUAD])
cand = np.where(is_2d & np.isin(elem_id, shell_id_set))[0]
id_to_cell = {elem_id[ci]: ci for ci in cand}   # first wins; verified to have no duplicates
ordered_idx = [id_to_cell[sid] for sid in shell_ids]
vtp.cell_data[f"cell_stress_vm_t{t:.3f}"] = vonm[ordered_idx]
vtp.cell_data[f"cell_effective_plastic_strain_t{t:.3f}"] = eps[ordered_idx]
```

> **Before writing this mapping logic, verify that the shell element count of every run matches between the d3plot and the Curator VTP** (all 135 runs match here, with zero exceptions). If Curator's `WallNodeFilter` actually filters out some shell elements (not impossible for other geometry/parameter combinations), the "reorder by original order" assumption above breaks and you need per-node/per-element remap logic instead.

One run takes 4–5 seconds to process (all 51 time steps); all 135 runs take about **10 minutes**.

### 6.3 Add the two targets to the config

```yaml
datapipe:
  dynamic_targets:
    - effective_plastic_strain
    - stress_vm

model:
  out_dim: 250   # (51-1) * 5 = 50 * (3 displacement + 1 strain + 1 stress), which matches the default in the original bumper_geotransolver_oneshot.yaml
```

### 6.4 Known issue: displacement accuracy degrades, worse the longer you train

Measured results (same 121 training runs, same model/hyperparameters, only the stress/strain targets added):

| Epoch | Displacement MSE (mm², raw scale) | Stress MSE | Plastic strain MSE |
|---|---|---|---|
| 100 | 70.8 | 0.00910 | 0.000109 |
| 500 | 50.8 | 0.01061 | 0.000039 |
| 900 | 99.4 | 0.01065 | 0.000024 |
| 1100 | **252.6** | 0.01047 | 0.000029 |
| 1500 | 137.8 | 0.00991 | 0.000026 |

- **Plastic strain**: converges smoothly and stabilizes at a very low error after 700 epochs.
- **Stress**: oscillates between 0.0095 and 0.0114 throughout without truly converging, but doesn't get worse either — it's simply stuck.
- **Displacement**: **unstable; gets worse and noisier the longer it trains** (completely unlike the smooth convergence of the displacement-only run on the same data).

Suspected cause: `train.py` uses a single `torch.nn.MSELoss()` that sums the error over all 5 channels directly (displacement in raw mm scale, stress/strain on a small 0–1 scale) without per-channel normalization or weighting. The gradients of the three quantities interfere, and longer training drags down the displacement that was originally learned well. **This is not a matter of insufficient training time** — this guide verified that training to 1500+ epochs does not fix it on its own; the loss needs to be changed (e.g. compute per-channel MSE and take a weighted average, or normalize by each channel's data standard deviation). This is left for future work; this guide simply records the current state honestly.

If you only need an accurate displacement surrogate and don't need stress/strain, keeping `dynamic_targets: []` (the Part 4 default) is currently the only path verified to converge fully.

---

## Part 7 — Results: Displacement-Only Model vs Displacement + Stress/Strain Model

Same 121 training runs, same GeoTransolver architecture; the only difference is whether stress and plastic strain are also predicted. Both models were run on all 135 runs with `post_processing/export_pred_vtu.py`, and all errors are computed on the 9 test runs (`run91`–`run99`), jointly over all nodes and all 50 predicted time steps. All figures below are in [`figures/`](figures/).

| | Displacement-only model | Displacement + stress/strain model |
|---|---|---|
| checkpoint | `outputs/checkpoints_full/GeoTransolverOneShot.0.200.mdlus` | `outputs/checkpoints_stress/GeoTransolverOneShot.0.1500.mdlus` |
| `dynamic_targets` / `out_dim` | `[]` / 150 (50 × 3) | `[effective_plastic_strain, stress_vm]` / 250 (50 × 5) |
| Training epochs | 200 | 1500 |
| Predicted VTUs | `data_full/compare_vtu/predict_disponly/` | `data_full/compare_vtu/predict/` |
| Error table | `data_full/compare_vtu/metrics_disponly.csv` | `data_full/compare_vtu/metrics.csv` |

### 7.1 Error (relative L2 %, lower is better)

`error_% = 100 × ‖pred − true‖₂ / ‖true‖₂`; `disp` is the displacement vector relative to t0.

| split | Displacement-only: disp | Stress model: disp | Stress model: eps | Stress model: von Mises |
|---|---|---|---|---|
| train | 12.70 | **3.74** | 35.79 | 16.44 |
| val | 8.02 | 8.52 | 66.46 | 30.52 |
| **test** | **13.60** | 42.91 | 135.07 | 59.25 |

The stress model's displacement error is only 3.7% on train but 42.9% on test — **overfitting**: it fits the training data well but generalizes poorly. The displacement-only model is about the same on train and test (12.7% / 13.6%), generalizes stably, and is three times better on test.

### 7.2 R² scatter plots (test, per-node true vs pred)

Produced with `post_processing/plot_r2_scatter.py`: 9 test runs × 50 time steps × all 13,675 nodes = 6,153,750 points per field, all included in R² (`1 − SS_res / SS_tot`), shown as a 2D histogram (log color scale).

| | R² (test, 50 time steps) | R² (test, final state only, t = 100 ms) |
|---|---|---|
| Displacement-only model: displacement \|u\| | **0.979** | **0.980** |
| Stress model: displacement \|u\| | 0.608 | 0.641 |
| Stress model: plastic strain eps | −0.857 | −1.348 |
| Stress model: von Mises stress | 0.143 | −0.121 |

"Final state only" is `plot_r2_scatter.py --last_frame`: only time step 050 (9 runs × 13,675 nodes = 123,075 points), matching how a surrogate that predicts only the final state would be evaluated (see Part 8). The displacement-only model gives almost the same result both ways, showing its R² isn't propped up by the small early deformations; the final-state displacement RMSE is 10.41 mm (vector) and the relative L2 is 11.4%.

**Displacement-only model** — the points hug the diagonal:

![R² scatter, position-only model, test set](figures/r2_scatter_test_disponly.png)

Final state only:

![R² scatter, position-only model, test set, final state](figures/r2_scatter_test_disponly_last.png)

**Displacement + stress/strain model** — displacement falls almost entirely above the diagonal (systematic overestimation, growing with deformation); most true plastic strain values are 0, yet predictions scatter above and below 0; von Mises stress is widely scattered, even with physically impossible negative values:

![R² scatter, stress + strain model, test set](figures/r2_scatter_test_stress.png)

> **Do not compute R² on absolute coordinates.** The beam is 2 m long (y from −1012 to +1012 mm), so nearly all the variance comes from the geometry itself, and even a "no deformation at all" prediction gets R² ≈ 0.9999 on absolute coordinates. On the same test data, the stress model's R² is 0.9995 on absolute coordinates but only 0.608 on displacement. On the same data, R² and relative L2 are interconvertible: `R² = 1 − relL2² × Σy² / Σ(y − ȳ)²`, so one metric can't be good while the other is bad.

### 7.3 True / Pred / Error animation (test `run91`)

Produced with `post_processing/make_true_pred_error_gif.py`; the three columns are **Ground Truth | Prediction | Error = abs(Prediction − Ground Truth)**. The error column is drawn on the ground-truth deformed shape with an independent color range (0 to the maximum error over all time steps), showing where the model is wrong, not just by how much.

**Displacement-only model** (maximum position error at the last step ~25 mm):

![run91 true / pred / error, position-only model](figures/run91_disponly_true_pred_error.gif)

**Displacement + stress/strain model** (rows: displacement, von Mises stress, plastic strain; maximum position error at the last step ~50 mm):

![run91 true / pred / error, stress + strain model](figures/run91_stress_true_pred_error.gif)

The stress model animations for all 9 test runs are in `outputs/test_gifs/runN_true_pred.gif`. To regenerate the displacement-only model animation:

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\make_true_pred_error_gif.py `
  --exact_dir outputs\exact_vtps_full\rank0\run91 `
  --pred_dir outputs\predicted_vtps_full\rank0\run91 `
  --reference_vtp data_full\vtk\test\run91.vtp `
  --output_gif figures\run91_disponly_true_pred_error.gif `
  --fields displacement
```

### 7.4 Conclusions

- **For a displacement surrogate, use the displacement-only model** (`dynamic_targets: []`): test displacement R² 0.979, relative L2 13.6%.
- **Adding stress/strain targets drags down displacement** (test R² 0.979 → 0.608), and stress/strain themselves have almost no predictive power on test (R² 0.14 / −0.86). See 6.4 for the cause: a single `MSELoss` summing channels of different scales.
- The percentage errors for `uy`, `uz`, and plastic strain are especially large mainly because the true values are small (impact is along x; plastic strain is non-zero only locally). For these quantities, absolute error (mm) or normalizing by the maximum value is more meaningful.

---

## Part 8 — Related Work: Also a Bumper, but Not the Same Case

R. Gulakala, M. Stoffel, *Global Graph Surrogates and Neural Graph Elements for Computational Mechanics*, PAMM 26(4), e70233, 2026 (open access, [doi:10.1002/pamm.70233](https://doi.org/10.1002/pamm.70233)). This paper also uses a graph neural network (DI-GNN) as a surrogate for an aluminum car bumper crash, but the model, data, and evaluation all differ from this guide, so **the numbers are not directly comparable**.

### 8.1 Case comparison

| | Paper | This guide |
|---|---|---|
| Model source | Custom Abaqus model (with crash box) | Official OpenRadioss example `Bumper_Beam_AP_meshed` |
| Solver | Abaqus/Explicit | OpenRadioss |
| Material | Aluminum, Johnson–Cook (A = 520 MPa, B = 477 MPa, E = 70 GPa) | The example's original elasto-plastic shell material |
| Loading | Axial impact with one end fully fixed and prescribed velocity at the other end | Cylindrical rigid wall impact |
| DoE | Cross-section shapes A–E × length 1100/1200/1300 mm × depth 150/200/250 mm × thickness 1.0–3.0 mm, full factorial, **225 runs**; **cross-section topology varies** | Geometry scaling × impact velocity × thickness scaling × wall y position, **135 runs**; cross-section topology fixed, **loading varies** |
| Split | 180 / 45 (train / validation only; the paper's "test set of 45" is this 20%) | 121 / 5 / 9 (train / val / test) |
| Prediction | **Final state only**: displacement, stress, strain fields | **Full time history** (50 time steps); displacement, or displacement + plastic strain + von Mises |
| Model | DI-GNN: 1 FEMAT layer + 7 GATv2 layers, 8 heads, hidden 128, ~1.2M parameters, 500 epochs | GeoTransolver one-shot |
| Loss | MSE + displacement gradient loss + linear-elastic constitutive residual, two-stage (physics terms enabled after the data loss converges) | Plain MSE |

### 8.2 Results

Paper (45 runs, final-state displacement):

| Model | RMSE (mm) | R² |
|---|---|---|
| DI-GNN | 12.75 | 0.846 |
| EA-GNN | 14.05 | 0.785 |
| MeshGraphNet | 15.25 | 0.702 |

This guide's displacement-only GeoTransolver (9 test runs, all nodes):

| Evaluation scope | RMSE (mm) | R² | Relative L2 |
|---|---|---|---|
| 50 time steps | — | 0.979 | 13.6% |
| **Final state only** (same basis as the paper) | **10.41** | **0.980** | 11.4% |

(RMSE is the root mean square of the displacement vector error; the mean final-state test displacement is 69.6 mm, and the per-run maximum displacement ranges from 30 to 224 mm.)

Looking only at the final state, this guide's numbers are still better, but **that does not mean the model is better**:

1. The paper's DoE varies cross-section topology (5 cross-sections), which is harder to extrapolate than this guide's geometry scaling.
2. The deformation magnitudes differ (the paper doesn't give its displacement range), so RMSE in mm can't be compared directly; R² is less sensitive to magnitude but still depends on the data's own variance.
3. The paper has no independent test set — its 45 runs are the validation set; this guide's test set has only 9 runs.

### 8.3 Notes when reading the paper

- The node input in Eq. (3) includes the "stress state σᵢ"; the paper doesn't make clear whether this is the initial stress or the simulation result. If the latter, it amounts to putting the answer into the input.
- The constitutive loss uses the linear-elastic C, while the material is Johnson–Cook plastic; the authors themselves say it is only auxiliary guidance, not a physically consistent constraint.
- The captions of Figs. 5–7 state a length of 1500 mm, which doesn't match the 1100–1300 mm in Table 1.

### 8.4 Ideas worth borrowing

- **Geometry-aware normalization (LMGS)**: divide positions and displacements by L_ref (the maximum mesh dimension) and stress by E, so geometries of different sizes land on the same scale. This guide's DoE includes geometry scaling, so it's worth trying; the "stroke scaling" in deforming plate (`deforming_plate_surrogate` experiment G4) is the same kind of idea.
- **Two-stage loss**: train with data loss alone until convergence, then add the other terms. This could address the problem in 6.4: adding stress/strain targets dropped displacement R² from 0.979 to 0.608, so one could train displacement first and enable the stress/strain terms later (or weight them separately).

The LMGS normalization and two-stage loss from 8.4 were actually tried in the DI-GNN reproduction in Part 9: they did not help on this dataset's test set.

---

## Part 9 — Three-Model Comparison: GeoTransolver vs MeshGraphNet vs DI-GNN (Reproduction)

Same data, same task, three models:

- **GeoTransolver**: the original model in this guide (transformer with global context).
- **MeshGraphNet**: the graph neural network built into PhysicsNeMo, also used as a baseline in the paper.
- **DI-GNN**: our own reimplementation based on Section 3 of the Part 8 paper.

### 9.1 Common setup

- Data: 135 runs, 121 / 5 / 9 (train / val / test), same as Part 4.
- Task: **displacement only** (`dynamic_targets: []`), one-shot output of all 50 time steps.
- Training: 500 epochs with a cosine learning-rate schedule running the full cycle; evaluation uses the last epoch. The displacement-only GeoTransolver in Part 7 was trained for 200 epochs, but its schedule was set for 5000 epochs so the learning rate barely decayed, so it was retrained here (the old one is kept in `outputs/checkpoints_full/`).

| | GeoTransolver | MeshGraphNet | DI-GNN (reproduction) |
|---|---|---|---|
| Config | `bumper_openradioss_oneshot` + `datapipe.dynamic_targets=[] model.out_dim=150` | `bumper_mgn_oneshot` | `bumper_dignn_oneshot` |
| Class (`rollout.py`) | `GeoTransolverOneShot` | `MeshGraphNetOneShot` | `DIGNNOneShot` (new) |
| Data representation | Point cloud | Graph (mesh edges) | Graph (mesh edges) |
| Parameters | 7.16M | 2.35M | 0.32M |
| Optimizer / lr | Muon / 1e-4 | Muon / 1e-4 | Adam / 1e-3 → 1e-5 (as in the paper) |
| Per epoch (RTX 4060 Ti) | 20 s | 23 s | 7 s |
| Training folder | `outputs_geotransolver/` | `outputs_mgn/` | `outputs_dignn/` |

Commands (run from this folder):

```powershell
$PY = "..\..\..\.venv\Scripts\python.exe"
& $PY train.py --config-name=bumper_dignn_oneshot
& $PY train.py --config-name=bumper_mgn_oneshot
& $PY train.py --config-name=bumper_openradioss_oneshot hydra.run.dir=./outputs_geotransolver `
  'training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train' 'training.raw_data_dir_validation=${hydra:runtime.cwd}/data_full/vtk/val' `
  'training.global_features_filepath=${hydra:runtime.cwd}/dataset_generation/global_features.json' `
  'inference.raw_data_dir_test=${hydra:runtime.cwd}/data_full/vtk/test' training.num_training_samples=121 training.num_validation_samples=5 `
  training.epochs=500 training.validation_freq=25 training.save_checkpoint_freq=50 'datapipe.dynamic_targets=[]' model.out_dim=150
# Evaluate + export VTU (predict_<tag>/, metrics_<tag>.csv, summary_<tag>.json)
& $PY post_processing\export_pred_vtu.py --run_dir outputs_dignn --tag dignn      # the other two: outputs_mgn / outputs_geotransolver
& $PY post_processing\plot_model_comparison.py
```

> **On an 8 GB GPU, run only one training at a time.** Running all three at once fills VRAM, Windows starts paging VRAM to system memory, and each epoch goes from 20 seconds to over 100 seconds.

### 9.2 How DI-GNN was reproduced

`rollout.DIGNNOneShot` implements Section 3 of the paper using PyG's `GATv2Conv`. Where the paper is unclear or doesn't fit this data, it was handled as follows:

| Paper | This implementation |
|---|---|
| Node features h = [x, u_bc, σ, m] | x is LMGS-normalized; u_bc = impact velocity, wall y position; m = thickness scale. σ (initial stress) is 0 in this data and is omitted |
| FEMAT (Eqs. 5–6): GATv2 + W_x·Δx + W_m·Δm + W_d·(d_i⊙d_j) | First layer is `GATv2Conv(edge_dim=8)` with edge features [standardized dx, dy, dz, \|d\|, Δm, d_i⊙d_j]. A single linear map over the concatenated edge features is equivalent to adding three separate W terms. d_i is the shell normal estimated by PCA over neighbor positions, taken in absolute value because the sign of the normal is arbitrary |
| 1 FEMAT + 7 GATv2, 8 heads, hidden 128, LeakyReLU 0.2 | Same. Additionally, each layer has residual + LayerNorm (not mentioned in the paper) and gradient checkpointing, otherwise it doesn't fit in 8 GB |
| Material conditioning M before decoding | The material and loading vector is concatenated to the latent before the decoder |
| LMGS (Eqs. 7–9): L_ref = maximum inter-node distance | L_ref uses the bounding-box diagonal (an upper bound on the maximum distance, avoiding all pairwise node distances); the network outputs u / L_ref |
| Gradient loss (Eq. 11), λ₁ = 0.1, enabled after the data loss converges | Displacement gradients via finite differences along edges, error divided by edge length (normalized by mean edge length); enabled at epoch 250 |
| Constitutive loss (Eqs. 13–14), λ₂ = 0.01 | **Not used**: it requires predicted stress and plastic strain, which a displacement-only model doesn't output |
| ~1.2M parameters | 0.32M. With hidden 128 and 8 layers as written in the paper, this is the number you get; the paper is internally inconsistent |
| Predicts final state only | Predicts all 50 time steps at once, like the other two models |

### 9.3 Results

9 test runs, all nodes. "All time steps" uses the 50 predicted time steps; "final state" uses only t = 100 ms. Errors are relative L2 per run, then averaged; R² and RMSE are computed over all nodes pooled together:

| Model | All time steps: relative L2 mean / median | All time steps: R² | Final state: R² | Final state: RMSE |
|---|---|---|---|---|
| **GeoTransolver** | **14.5% / 13.4%** | **0.970** | **0.967** | **12.8 mm** |
| MeshGraphNet | 20.4% / 19.5% | 0.912 | 0.901 | 19.5 mm |
| DI-GNN (reproduction) | 31.0% / 21.0% | 0.847 | 0.863 | 30.2 mm |

On train / val all three models do well, with small differences:

| Model | train relative L2 | val relative L2 | val R² (final state) |
|---|---|---|---|
| GeoTransolver | 3.8% | 5.7% | 0.988 |
| MeshGraphNet | 3.8% | 6.8% | 0.970 |
| DI-GNN | 5.8% | 7.5% | 0.989 |

![Displacement error per model, test set](figures/model_comparison_error.png)

![R² per model, test set](figures/model_comparison_r2.png)

![Final-frame R² scatter per model, test set](figures/model_comparison_r2_final.png)

The mean final-state relative L2 (orange bars) is inflated by the low-deformation runs run97–99: their maximum displacement is only about 30 mm, so a 30 mm prediction offset is a 100% error. DI-GNN's mean final-state relative L2 is 92%, but its median is only 20%; R² and RMSE give a fairer picture.

Per-run errors are in `data_full/compare_vtu/metrics_{geotransolver,mgn,dignn}.csv`, and the VTUs are in `predict_{geotransolver,mgn,dignn}/`, which can be viewed side by side with `openradioss/` in ParaView.

### 9.4 Why the gap is so large: the test set is an extrapolation test

All 9 test runs (run91–99) are **wide geometry (geo_scale_y = 2) + low velocity (−3 mm/ms)**. This combination never appears in train: wide geometry was only paired with −7 and −5 mm/ms, and −3 mm/ms was only paired with other geometries. So the test set evaluates "an unseen parameter combination", while val (wide geometry + −5 mm/ms) is almost entirely within the training distribution.

- **Within the distribution (train / val), all three models do well.** DI-GNN's val R² even matches GeoTransolver's, with 1/20 of the parameters. This agrees with the paper's conclusion (the paper claims "high predictive accuracy within the training distribution", and the paper's test set is its validation set).
- **When extrapolating, GeoTransolver with its global context is the most robust.** Both graph neural networks rely on local message passing: MGN with 15 steps, DI-GNN with 8 layers, each step passing information only to neighboring nodes, while the bumper has 13,675 nodes — information can't reach the global response of the whole beam.
- **DI-GNN does worst on the 3 thick-plate runs (run97–99, errors 48–67%).** The other two models are also worst on these 3 runs, just less severely.
- **LMGS normalization may actually hurt here**: the wide geometry has a larger L_ref, so the network's u / L_ref output must be scaled up more, while the low velocity makes displacements smaller; both effects must be inferred from an unseen combination.
- **The two-stage gradient loss shows no clear effect**: after enabling it at epoch 250, val MSE kept decreasing (0.0022 → 0.0016), but the learning rate was decaying at the same time, so the two can't be separated.

**Conclusion**: for predictions on unseen parameter combinations, GeoTransolver is best, followed by MeshGraphNet. DI-GNN suits the paper's use case of interpolation within a known distribution: small model, fast training (1 hour vs 2.8 hours for GeoTransolver), and in-distribution accuracy close to GeoTransolver.

> Each model was trained only once, without repeats over different seeds; the test set has only 9 runs, all from the same extrapolation combination. The large-gap conclusion (GeoTransolver > MGN > DI-GNN) is credible, but don't over-interpret differences within a few percentage points. DI-GNN was rewritten from the paper's text, not the authors' code, and any of the differences listed in 9.2 may affect the results.

---

## Part 10 — Interactive Surrogate in Kit-CAE: Sliders, Live Geometry, Inference

The trained GeoTransolver (Part 9, `outputs_geotransolver/`) is wrapped as an interactive tool in [Kit-CAE](https://github.com/NVIDIA-Omniverse/kit-cae) (NVIDIA's Omniverse reference app for CAE data): one slider per DOE parameter, the beam and the rigid wall update in the viewport as you drag, and the predicted 100 ms crash response is shown as a colored, animated deformation.

### 10.1 Architecture

```
Kit-CAE (Kit's own Python: omni.ui, USD)                 PhysicsNeMo .venv (torch 2.14 + cu130, physicsnemo)
┌──────────────────────────────────────┐   HTTP JSON   ┌─────────────────────────────────────────────┐
│ omni.cae.bumper_surrogate            │ ────────────> │ kit_inference/server.py                     │
│  - 5 sliders (training ranges)       │  POST /predict │  - GeoTransolverOneShot, epoch 500, loaded once│
│  - live geometry: points x(1,sy,sz), │ <──────────── │  - scales the base mesh like the DOE        │
│    wall moved to rwall_origin_y      │  displacement  │  - returns 51 frames x 13,675 nodes x 3     │
│  - |u| coloring, frame slider, Play  │  [51, N, 3]    │  - extrapolation warning                    │
└──────────────────────────────────────┘               └─────────────────────────────────────────────┘
```

- **Inference runs outside Kit.** Kit has its own Python without torch or physicsnemo; installing them into Kit risks version conflicts. The server runs in the PhysicsNeMo virtual environment and the extension starts it automatically if it is not running.
- **Geometry is scaled exactly like the DOE.** `generate_dataset.py` multiplies the `/NODE` coordinates by `(1, geo_scale_y, geo_scale_z)` about the origin, so the server and the extension do the same to the base mesh (run1, geo_scale 1, 1). The rigid wall is `/RWALL/CYL/1`: a z-axis cylinder of diameter 254 mm at x = −170 mm, moved in y by `rwall_origin_y`.
- **Velocity and thickness do not change the geometry**; they only change the prediction.
- **The extension drives the frames itself** (an update callback sets the mesh points of the current frame) instead of relying on USD time samples, which the Kit-CAE guidelines warn may not drive the rendered output.

### 10.2 Files

| File | Purpose |
|---|---|
| `kit_inference/server.py` (this folder) | Inference server: `GET /health`, `GET /mesh`, `POST /predict` (stdlib `http.server`, no extra packages) |
| `kit-cae/source/extensions/omni.cae.bumper_surrogate/` | The Kit extension: `extension.py` (window, controller), `scene.py` (USD mesh, wall, camera, colormap), `client.py` (HTTP client, server start) |
| `.../omni.cae.bumper_surrogate/config/extension.toml` | Settings: `serverUrl`, `serverPython`, `serverScript`, `vehicleNpz`, `showOnStartup` (see 10.3 step 5) |
| `.../omni.cae.bumper_surrogate/scripts/smoke_test.py` | End-to-end test inside Kit with screenshots |
| `kit-cae/source/extensions/omni.cae.bundle/config/extension.toml` | `omni.cae.bumper_surrogate` added, so it loads with `omni.cae.kit` |
| `vehicle_context/convert_camry.py` (this folder) | Converts the CCSA 2012 Toyota Camry FE model into `camry_vehicle.npz`, placed at the beam (10.7) |
| `vehicle_context/camry_vehicle.npz` | The converted car: 1.45 M faces in 10 display groups, 24 MB (generated, not part of the CCSA download) |

### 10.3 Installation

What was installed on this machine (Windows 10, RTX 4060 Ti 8 GB, driver 616.92), in order. Steps 1–2 are one-time; step 3 needs the PhysicsNeMo environment and the trained model from Parts 1 and 9.

| Component | Version used | Where |
|---|---|---|
| Kit-CAE | 3.0.0 (`git log`: "Release Kit-CAE 3.0.0") | `C:\code\2-cae\kit-cae` |
| Kit SDK | 110.1.3 (picked automatically, saved in `.kit_selection.json`) | downloaded by the build into `C:\packman-repo` |
| Visual Studio 2022 Build Tools | 17.14 (C++ workload) | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |
| PhysicsNeMo virtual environment | from Part 1.4 (torch 2.14 + cu130) | `C:\code\2-cae\physicsnemo\.venv` |
| Model | GeoTransolver, epoch 500 (Part 9) | `bumper_beam/outputs_geotransolver/` |

**Step 1 — Get Kit-CAE**

```powershell
cd C:\code\2-cae
git clone https://github.com/NVIDIA-Omniverse/kit-cae.git
```

Check the prerequisites from the Kit-CAE docs: an RTX GPU with at least 8 GB (16 GB recommended), and no other Kit instance running.

**Step 2 — Install the C++ compiler (Visual Studio Build Tools)**

Kit-CAE compiles its USD schemas (C++) during the build, so Windows needs **Visual Studio 2019 or 2022 with the C++ workload**. Without it, `repo.bat build` cannot compile anything. The full IDE is not needed; the Build Tools are enough. Install them with winget, unattended:

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --source winget `
  --accept-package-agreements --accept-source-agreements `
  --override "--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

- `Microsoft.VisualStudio.Workload.VCTools` = "Desktop development with C++"; `--includeRecommended` adds the MSVC compiler and the Windows SDK.
- 3.4 GB on disk after installation (measured); 10–30 minutes. Windows shows a **UAC prompt: click Yes**, or the install waits forever.
- The alternative is the graphical installer: Visual Studio 2022 (Community or Build Tools), and tick **Desktop development with C++**.

Check that the C++ tools are there:

```powershell
& "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -products * `
  -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
# -> C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
```

**Step 3 — Build Kit-CAE (with the bumper extension)**

The extension is already in the source tree (`source/extensions/omni.cae.bumper_surrogate/`) and listed in `omni.cae.bundle`, so the normal build includes it:

```powershell
cd C:\code\2-cae\kit-cae
.\repo.bat --set-token vs_version=vs2022 build -r
```

- The first build selects the Kit SDK version, downloads the Kit SDK and the extensions it needs (measured: 4.1 GB in `C:\packman-repo`; `_build` itself is 0.55 GB because it mostly links into that cache), generates the USD schema code, compiles it with MSVC, and links the extensions. On this machine the build step took **212 s** after the downloads; plan for 30–60 minutes the first time, depending on the connection.
- A successful build ends with `BUILD (RELEASE) SUCCEEDED`. The result is in `_build\windows-x86_64\release\`; the bumper extension is a link: `_build\windows-x86_64\release\exts\omni.cae.bumper_surrogate\omni\cae\bumper_surrogate -> source\...\python`.
- The build **links** the extension's `python/`, `config/` and `docs/` folders to the source, so editing the Python code or a setting in `extension.toml` needs **no rebuild**, only a Kit restart. Adding a new extension or changing `[dependencies]` needs `build -r` again (the build resolves dependencies and writes the version lock).

> **Pitfall — exit code 55 during the build.** The build's last step (`precache_exts`) resolves every extension dependency against the extension registry. Declaring something that is not an extension fails it: `No versions of omni.kit.app that satisfies: omni.cae.bumper_surrogate-1.0.0 depends on omni.kit.app`. `omni.kit.app` is part of the Kit core; import it in Python without listing it under `[dependencies]`.

**Step 4 — Launch**

```powershell
cd C:\code\2-cae\kit-cae
.\repo.bat launch -n omni.cae.kit
```

- The **first launch compiles the RTX shaders**: the window appears after about 20 s, but the viewport only renders after about **5 minutes** (`RTX ready` at 293 s in the log). Later launches render after about 17 s.
- The **Bumper Beam Surrogate** panel opens docked right of the viewport (also under **Window > Bumper Beam Surrogate**) and connects to the inference server.
- The log line `[ext: omni.cae.bumper_surrogate-1.0.0] startup` (console, or `kit-cae\logs\omni.cae.kit.log`) confirms the extension loaded.

**Step 5 — Inference server**

Nothing to install: the server only uses packages already in the PhysicsNeMo venv (torch, physicsnemo, numpy, pyvista) and the Python standard library (`http.server`). The extension starts it on first use (about 1 minute for the first model load) with the paths in `extension.toml`:

```toml
exts."omni.cae.bumper_surrogate".serverUrl = "http://127.0.0.1:8765"
exts."omni.cae.bumper_surrogate".serverPython = "C:/code/2-cae/physicsnemo/.venv/Scripts/python.exe"
exts."omni.cae.bumper_surrogate".serverScript = "C:/code/2-cae/physicsnemo/examples/structural_mechanics/bumper_beam/kit_inference/server.py"
```

On another machine or folder, change these two paths (no rebuild needed: `extension.toml` settings can also be passed at launch, e.g. `--/exts/omni.cae.bumper_surrogate/serverPython=D:/...`). To run the server by hand instead, for example to see its console:

```powershell
cd C:\code\2-cae\physicsnemo\examples\structural_mechanics\bumper_beam\kit_inference
..\..\..\..\.venv\Scripts\python.exe server.py        # "Listening on http://127.0.0.1:8765"
curl http://127.0.0.1:8765/health                     # model, checkpoint, nodes, parameter ranges
```

When the extension started the server, its output goes to `kit_inference/server_kit.log`. The server keeps running after Kit closes and is reused by the next launch; stop it in Task Manager (`python.exe`) when not needed.

> **Pitfall — full-window screenshots.** `omni.kit.renderer_capture` (captures the whole window, with the UI) comes from the extension `omni.kit.renderer.capture`, which `omni.cae.kit` does not enable, and the module name differs from the extension name. Enable it first: `app.get_extension_manager().set_extension_enabled_immediate("omni.kit.renderer.capture", True)`, then `import omni.kit.renderer_capture` and call `capture_next_frame_swapchain(path, omni.appwindow.get_default_app_window())`. For render-only images use `omni.kit.viewport.utility.capture_viewport_to_file`.
>
> **Pitfall — "save changes?" on exit.** The extension builds its scene in the startup stage, so Kit asks to save on exit and a scripted run hangs at that dialog. Launch scripted runs with `--/app/file/ignoreUnsavedOnExit=true`.

### 10.4 Using it

| Control | Effect |
|---|---|
| Length scale (y), Height scale (z) | Beam rescaled immediately (0.5–2.0, the training range) |
| Wall position (y) | Rigid wall moved immediately (0–240 mm) |
| Impact velocity, Thickness scale | No geometry change; used by the next prediction |
| Predict / "Predict automatically" | Sends the parameters to the server; with auto on, 0.15 s after the slider stops |
| Frame slider, Play, \|<, >\| | Steps through the 51 frames (0–100 ms, 2 ms apart) |
| Frame camera | Resets the view to the whole beam and wall (to the whole car when the vehicle is shown) |
| Show vehicle | Shows the CCSA 2012 Toyota Camry around the beam, so you can see where a bumper beam sits in a car (10.7) |

While the parameters differ from the last prediction, the beam is shown undeformed in grey; after the prediction it is deformed and colored by displacement magnitude |u|, on a scale fixed over the 51 frames (legend in the window). A prediction takes about **100 ms** on the server (RTX 4060 Ti) with the GPU to itself, 140–330 ms while Kit renders on the same GPU, plus transfer of the 8 MB result.

**Extrapolation warning.** Part 9 showed that the error triples on parameter combinations never trained on. The server therefore flags a parameter set when a value is outside the training range, when no training run lies within 26% of the parameter range in every parameter, or when the geometry was trained only with other velocities. The window shows these reasons in orange. For example, the test run run91 (geo_scale_y = 2, velocity −3 mm/ms) is flagged: "this geometry was trained only with velocity_x in [−7.0, −5.0]".

### 10.5 Verification

The server was checked against the predictions exported in Part 9: for run91 and run1, the server's displacement at 100 ms matches `data_full/compare_vtu/predict_geotransolver/` to within 1.2e-4 mm.

`scripts/smoke_test.py` runs inside Kit, drives the extension through its scripting API (`omni.cae.bumper_surrogate.get_controller()`), checks the USD mesh numerically against the server output at each step, and saves a viewport image and a full-window image (with the UI) per step:

```powershell
cd C:\code\2-cae\kit-cae
$env:BUMPER_SMOKE_OUT = "C:\code\2-cae\kit-cae\_testoutput\bumper_surrogate"
.\repo.bat launch -n omni.cae.kit -- --exec source/extensions/omni.cae.bumper_surrogate/scripts/smoke_test.py --/app/asyncRendering=false --/app/file/ignoreUnsavedOnExit=true
```

| Step | What is checked |
|---|---|
| 1 | Extension connected to the server; base mesh loaded (13,675 nodes) |
| 2 | Prediction with the default parameters; viewport mesh = server prediction at 100 ms |
| 3 | Live geometry change (geo_scale_y 2, geo_scale_z 0.5, wall y 240): beam scaled, wall moved, undeformed before predicting |
| 4 | Prediction for the new geometry at 50 ms and 100 ms; viewport mesh = server prediction |
| 5 | run91 parameters: extrapolation warning shown |
| 6 | Auto prediction after a slider change |
| 7 | Playback from 0 to 100 ms |
| 8 | Vehicle shown (loaded, visible), at 0 ms and 100 ms; hidden again |

Results: see 10.6.

### 10.6 Test results

Final run: **13 of 13 checks passed**, with the inference server started by the extension itself (it was not running beforehand). The viewport mesh matched the server prediction exactly (max difference 0 mm) at every checked step. A prediction took 140–330 ms on the server while Kit was rendering on the same GPU (about 100 ms with the GPU to itself).

| Check | Result |
|---|---|
| Extension connected (server auto-started) | PASS: `GeoTransolverOneShot (cuda, 13675 nodes)` |
| Base mesh loaded | PASS: 13,675 nodes, 13,626 quads |
| Prediction, default parameters; viewport = server at 100 ms | PASS: max difference 0 mm |
| Live geometry: y × 2, z × 0.5, undeformed | PASS: y max 2023.7 mm, z max 37.5 mm |
| Live geometry: wall moved | PASS: wall at (−170, 240, 0) |
| Prediction for the new geometry; viewport = server | PASS: max difference 0 mm |
| Extrapolation warning (run91 parameters) | PASS: "this geometry was trained only with velocity_x in [−7.0, −5.0]" |
| Auto prediction after a slider change | PASS |
| Playback 0 → 100 ms | PASS: frame 50 reached |
| Vehicle loaded and visible | PASS: 1,452,766 faces (847,843 in the body structure) |
| Vehicle hidden again | PASS |

Default parameters at 100 ms. The beam has wrapped around the wall: blue where the wall holds it, red/orange at the free ends, which keep moving. The surrogate panel is docked right of the viewport:

![Kit-CAE, default parameters, 100 ms](figures/kit_02_default_t100ms.png)

Live geometry change before predicting (length × 2, height × 0.5, wall moved to y = 240 mm): the beam is rescaled and shown undeformed in grey until the next prediction:

![Live geometry change](figures/kit_03_geometry_live.png)

The same geometry after prediction, at 50 ms and 100 ms. The bend forms at the wall's new position and grows over time:

![50 ms](figures/kit_04_t050ms.png)

![100 ms](figures/kit_05_t100ms.png)

The test run run91 (wide geometry, −3 mm/ms) with the extrapolation warning in the panel:

![Extrapolation warning](figures/kit_06_extrapolation_warning.png)

The y × 2 + z × 0.5 case above is also flagged as an extrapolation (nearest training run 33% away). That is correct: the DOE scaled only one axis at a time.

**Visual problems found in the screenshots and fixed** (the numeric checks passed from the first run; only the screenshots showed these):

| Seen in the screenshot | Cause | Fix |
|---|---|---|
| Beam cut off at both ends | camera distance not derived from the field of view | distance = 1.15 × beam length / (2 tan(FOV/2)) |
| Colors washed out, pastel | RTX treats `displayColor` as **linear**; the colormap values were sRGB. Extra lights on top of Kit-CAE's `/Environment` | write `rgb ** 2.2`; add lights only if the stage has none |
| Yellow "Stage units changed to mm" toast over the UI | `UsdGeom.SetStageMetersPerUnit(stage, 0.001)` | leave metersPerUnit alone (coordinates are still mm) |
| Panel floating over the viewport; result cut off | default floating window | dock right of the viewport (`window.dock_in(viewport, ui.DockPosition.RIGHT, 0.30)`), compact layout |

At 1920 × 1080 the playback row sits just below the fold of the panel; scroll the panel to reach it.

### 10.7 Vehicle context: where the bumper beam sits in a real car

**Show vehicle** in the panel places a complete car around the beam: the **2012 Toyota Camry detailed finite element model (v5a)** of the [Center for Collision Safety and Analysis (CCSA), George Mason University](https://www.ccsa.gmu.edu/models/2012-toyota-camry), developed under FHWA sponsorship. It is a free LS-DYNA model (58.5 MB zip; 1,086 parts, 2.26 M elements, mm) reverse-engineered from a real car and validated against full-scale crash tests. CCSA asks that CCSA at GMU and the FHWA be acknowledged when the model is used. The download is not redistributed here: `convert_camry.py` reads it locally.

```powershell
# 1. download and unzip (once)
mkdir C:\code\2-cae\samples\ccsa_camry_2012; cd C:\code\2-cae\samples\ccsa_camry_2012
curl.exe -L -o camry_2012_v5a.zip https://media.ccsa.gmu.edu/model/2012-toyota-camry-detailed-v5a.zip
tar -xf camry_2012_v5a.zip
# 2. convert (about 20 s) -> vehicle_context\camry_vehicle.npz
cd C:\code\2-cae\physicsnemo\examples\structural_mechanics\bumper_beam\vehicle_context
..\..\..\..\.venv\Scripts\python.exe convert_camry.py --key C:/code/2-cae/samples/ccsa_camry_2012/2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key
```

What the conversion does:

- **Reads** `*PART`, `*NODE` and `*ELEMENT_SHELL` (fixed-width LS-DYNA format). Solid elements are skipped; the engine and transmission in this model are mostly solids or null shells, so they are not shown.
- **Sorts the parts into display groups by name** (first match wins); spot welds, null shells, trim, airbags, suspension and exhaust are dropped:

  | Group | Parts | Faces | Look in Kit |
  |---|---|---|---|
  | paint | hood, doors, trunk lid, fenders, roof, body sides, rear bumper cover (outer skins) | 272,701 | pearl white |
  | structure | body-in-white: rails, pillars, floor, rockers, firewall, strut towers, inner panels | 847,843 | steel grey |
  | glass | windshield, rear window, door windows (outer layer of the laminated glass only) | 39,811 | dark tint |
  | tires / rims | 4 wheels | 47,876 / 27,460 | black / silver |
  | headlights / taillights | | 8,359 / 9,933 | light / red |
  | interior | seats, dashboard | 163,744 | dark |
  | camry_bumper_beam | the Camry's own front bumper beam (`24_bumperfront`) and crash boxes (`bumpermidrail`) | 16,620 | blue |
  | front_bumper_cover | front fascia | 18,419 | **hidden**: it sits in front of the beam and would cover it |

- **Places the car at the beam.** The Camry model has its front at x = 0 and its rear at x = −4,807 mm, so it is rotated 180° about z (x → −x, y → −y; a mirror would swap left and right), and the front-center of the Camry's bumper beam is moved onto the front-center of the OpenRadioss beam (x = −40 mm, y = 0, z = 0). Both keep their **real size**.

The car is **static** context: it does not move or deform during the crash animation; only the OpenRadioss beam does.

**What it shows.** The Camry's bumper beam is **1,183 mm** long; the OpenRadioss example beam is **2,024 mm** (y ±1012 mm), 1.7 times as long and wider than the car itself. With both at real size, the OpenRadioss beam and its crash boxes stick out on both sides of the car. The OpenRadioss example is a generic bumper beam, not a model of a particular car.

![Vehicle context, 0 ms](figures/kit_08_vehicle_t000ms.png)

![Vehicle context, 100 ms, with the panel](figures/kit_09_vehicle_t100ms.png)

**Problems found in the screenshots and fixed:**

| Seen in the screenshot | Cause | Fix |
|---|---|---|
| Translucent body rendered opaque (first try) | `UsdPreviewSurface` opacity, then OmniPBR cutout opacity, are not see-through in RTX Real-Time 2.0 (`/rtx/rendermode = RealTimePathTracing`) | dropped translucency: an opaque, colored car reads better anyway. (For see-through parts, a thin-walled `OmniGlass` works; with Kit-CAE's black background it turned the car almost black) |
| Whole car flat grey a few seconds after **Show vehicle** | the first use of an MDL material compiles its shader; the default material is shown meanwhile | wait: the colors appear after about 10–30 s, once per session. The smoke test waits 1,500 frames before this screenshot |
| Wheels black on the black background | Kit-CAE's default lighting leaves the wheel arches unlit | a dome fill light under the vehicle prim, shown and hidden with the car |
| Beam invisible at 0 ms | the colormap's low end (turbo) was near-black | low end lifted to dark blue |

Materials are created with Kit's `CreateMdlMaterialPrim` command (`OmniPBR.mdl`), the way `omni.cae.viz` creates its own.

---

## Appendix: Validation Setup (Run the Full Pipeline at Small Scale First)

Before running all 135 runs, it is strongly recommended to first take **a small batch you've already finished** (e.g. 20 runs: 14 train / 3 val / 3 test) through the complete pipeline (Curator → a few hundred training epochs → inference → animations) to confirm every command and path is correct, and only then let the 135-run batch run overnight. This guide was developed that way, which is how every command in Parts 2–5 was confirmed to be correct.

## File Overview

```
physicsnemo/examples/structural_mechanics/bumper_beam/   # fully self-contained folder with its own code + data + results
├── dataset_generation/                         # corresponds to the original openradioss_dataset_gen/bumper_beam/
│   ├── common/                                 # shared utilities copied from openradioss_dataset_gen/common/
│   │   ├── radioss_runner.py
│   │   ├── rename_d3plot.py
│   │   └── summary_utils.py
│   ├── templates/
│   │   ├── Bumper_Beam_AP_meshed_0000.rad     # starter deck (geometry/materials)
│   │   ├── Bumper_Beam_AP_meshed_0001.rad     # engine deck (with /ANIM output settings)
│   │   └── _inject_stress_strain.py           # Part 6 stress/strain injection script
│   ├── generate_dataset.py                    # DoE generator
│   ├── run_simulations.py                     # batch solver
│   ├── restructure_global_features.py
│   └── dataset/ , global_features.json        # 135 raw simulation outputs (26G)
├── conf/bumper_openradioss_oneshot.yaml        # experiment config used in this guide (copied along with the other shared configs)
├── conf/bumper_{mgn,dignn}_oneshot.yaml, conf/model/dignn_one_shot.yaml   # Part 9 MGN / DI-GNN
├── train.py / inference.py / datapipe.py / rollout.py / vtp_reader.py / utils.py
├── data_full/
│   ├── vtk/{train,val,test}/                   # 121/5/9 Curator .vtp files (training/inference input)
│   └── compare_vtu/
│       ├── openradioss/<split>/runN/           # ground-truth VTU time series (runN.pvd + vtu/)
│       ├── predict/<split>/runN/               # stress model predicted VTUs (runN.pvd + vtu/)
│       ├── predict_disponly/<split>/runN/      # displacement-only model predicted VTUs
│       ├── predict_{geotransolver,mgn,dignn}/  # Part 9 predicted VTUs for the three displacement-only models
│       ├── metrics.csv, metrics_disponly.csv   # per-run error (%) + split averages
│       ├── metrics_<tag>.csv, summary_<tag>.json   # Part 9: per-run errors; all-time-step / final-state R², RMSE
│       └── r2_scatter_per_node*.png            # test per-node true vs pred + R²
├── outputs_{geotransolver,mgn,dignn}/          # Part 9 training folders (checkpoints, stats, logs)
├── outputs/                                    # checkpoints_full, checkpoints_stress,
│                                                #   predicted/exact_vtps_*, test_gifs/, logs
├── demo/                                       # bumper_beam_pipeline_tutorial.ipynb (STE English tutorial)
├── kit_inference/server.py                     # Part 10 inference server for the Kit-CAE extension
├── vehicle_context/convert_camry.py, camry_vehicle.npz   # Part 10.7 CCSA 2012 Camry around the beam
├── post_processing/
│   ├── make_true_pred_error_gif.py             # PyVista animation (ground truth / prediction / error columns)
│   ├── export_vtu.py                           # ground truth -> VTU
│   ├── export_pred_vtu.py                      # checkpoint predictions -> VTU (--run_dir: any model)
│   ├── plot_model_comparison.py                # Part 9 three-model comparison plots
│   ├── plot_r2_scatter.py                      # test per-node true vs pred + R²
│   └── per_field_mse.py                        # per-channel error analysis
├── figures/                                    # model input/output diagram (Part 2.4, generated by make_io_diagram.py), Part 7 comparison figures
├── BUMPER_BEAM_REPRODUCTION.md                 # this document
├── INPUT_DECKS.md                              # explanation of the two OpenRadioss input decks
└── BumperBeam_Surrogate*.pptx , linkedin_post.txt
```

> Note: `train.py` / `datapipe.py` / `rollout.py` / `vtp_reader.py` / `utils.py` / `conf/` /
> `post_processing/` / `tests/` were **copied** from `examples/structural_mechanics/crash/`
> (where the same code also serves other experiments such as car-crash / crushcan). This means the two copies will diverge:
> if a bug is fixed in `crash/` later, it won't be synced here automatically and must be ported manually.
