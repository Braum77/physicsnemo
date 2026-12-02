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
Run one OpenRadioss case (starter + engine + th_to_csv) inside WSL from Windows.

OpenRadioss ships Linux binaries only (see bumper_beam, Part 1.1), so the commands run
through `wsl -d <distro> bash -lc ...` with the same environment as
bumper_beam/dataset_generation/common/radioss_runner.py.
"""

from __future__ import annotations

import os
import subprocess
import time

OPENRADIOSS_WSL = "/mnt/c/code/2-cae/OpenRadioss"
DISTRO = "Ubuntu-24.04"


def to_wsl(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"


def run_case(case_dir: str, name: str, threads: int = 1, timeout: float = 3600.0) -> dict:
    """Runs <case_dir>/<name>_0000.rad and _0001.rad. Returns timing and the TH CSV path."""
    r = OPENRADIOSS_WSL
    env = (f"export OPENRADIOSS_PATH={r} RAD_CFG_PATH={r}/hm_cfg_files OMP_STACKSIZE=400m "
           f"OMP_NUM_THREADS={threads} LD_LIBRARY_PATH={r}/extlib/hm_reader/linux64/:{r}/extlib/h3d/lib/linux64/:$LD_LIBRARY_PATH")
    cmd = (f"{env}; cd '{to_wsl(case_dir)}' && "
           f"{r}/exec/starter_linux64_gf -i {name}_0000.rad -nt {threads} > starter.log 2>&1 && "
           f"{r}/exec/engine_linux64_gf -i {name}_0001.rad > engine.log 2>&1 && "
           f"{r}/exec/th_to_csv_linux64_gf {name}T01 > th_to_csv.log 2>&1")
    t0 = time.time()
    p = subprocess.run(["wsl", "-d", DISTRO, "bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    return {"returncode": p.returncode, "seconds": time.time() - t0, "stderr": p.stderr[-2000:],
            "csv": os.path.join(case_dir, f"{name}T01.csv")}
