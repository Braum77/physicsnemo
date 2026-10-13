"""
Watch a training run's checkpoint directory and, each time a new checkpoint
appears, run inference on a single held-out run and render a fresh
True/Predicted GIF — without touching the running training process.

Usage (run alongside an active train.py, from examples/structural_mechanics/crash/):
    python post_processing/live_gif_watcher.py \
        --ckpt_dir outputs/checkpoints_stress \
        --config-name bumper_openradioss_oneshot \
        --run_name run91 \
        --poll_seconds 30
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = r"C:\code\2-cae\physicsnemo\.venv\Scripts\python.exe"


def latest_epoch(ckpt_dir: str) -> int | None:
    files = glob.glob(os.path.join(ckpt_dir, "checkpoint.*.pt"))
    epochs = []
    for f in files:
        m = re.search(r"checkpoint\.\d+\.(\d+)\.pt$", os.path.basename(f))
        if m:
            epochs.append(int(m.group(1)))
    return max(epochs) if epochs else None


def run_once(config_name: str, ckpt_dir: str, run_name: str, epoch: int, extra_overrides: list[str], live_root: str = "outputs_live") -> None:
    # Use a SEPARATE hydra output dir from the training run's ./outputs/ —
    # both processes chdir into their hydra run dir and touch launch.log,
    # so sharing one directory with the live training process causes
    # PermissionError: launch.log is in use by the training process.
    pred_dir = f"predicted_vtps_live_ep{epoch}"
    exact_dir = f"exact_vtps_live_ep{epoch}"
    ckpt_dir_abs = os.path.join(ROOT, ckpt_dir)
    print(f"[live_gif] epoch {epoch}: running inference...", flush=True)
    subprocess.run(
        [
            PYTHON, "inference.py", f"--config-name={config_name}",
            f"hydra.run.dir=./{live_root}/",
            f"training.raw_data_dir={ROOT}/data_full/train",
            f"training.raw_data_dir_validation={ROOT}/data_full/val",
            f"training.global_features_filepath={ROOT}/../openradioss_dataset_gen/bumper_beam/global_features.json",
            "training.num_training_samples=121",
            "training.num_validation_samples=5",
            f"training.ckpt_path={ckpt_dir_abs}",
            "training.num_dataloader_workers=0",
            f"datapipe.stats_dir={ROOT}/outputs/stats",
            f"inference.raw_data_dir_test={ROOT}/data_full/test_single",
            f"inference.output_dir_pred=./{pred_dir}",
            f"inference.output_dir_exact=./{exact_dir}",
            *extra_overrides,
        ],
        cwd=ROOT,
        check=True,
    )
    gif_path = f"{live_root}/live_gifs/{run_name}_epoch{epoch:05d}.gif"
    os.makedirs(os.path.join(ROOT, live_root, "live_gifs"), exist_ok=True)
    print(f"[live_gif] epoch {epoch}: rendering gif...", flush=True)
    subprocess.run(
        [
            PYTHON, "post_processing/make_true_pred_error_gif.py",
            "--exact_dir", f"{live_root}/{exact_dir}/rank0/{run_name}",
            "--pred_dir", f"{live_root}/{pred_dir}/rank0/{run_name}",
            "--reference_vtp", f"data_full/test_single/{run_name}.vtp",
            "--output_gif", gif_path,
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"[live_gif] epoch {epoch}: saved {gif_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True, help="Relative to the crash/ dir")
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--run_name", default="run91")
    parser.add_argument("--poll_seconds", type=int, default=30)
    parser.add_argument(
        "--override", action="append", default=[],
        help="Extra hydra override, e.g. training.global_features_filepath=...",
    )
    args = parser.parse_args()

    ckpt_dir_abs = os.path.join(ROOT, args.ckpt_dir)
    seen_epoch = None
    print(f"[live_gif] watching {ckpt_dir_abs} every {args.poll_seconds}s", flush=True)
    while True:
        ep = latest_epoch(ckpt_dir_abs)
        if ep is not None and ep != seen_epoch:
            try:
                run_once(args.config_name, args.ckpt_dir, args.run_name, ep, args.override)
                seen_epoch = ep
            except subprocess.CalledProcessError as e:
                print(f"[live_gif] epoch {ep} failed: {e}", flush=True)
                seen_epoch = ep  # don't retry the same failing epoch forever
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
