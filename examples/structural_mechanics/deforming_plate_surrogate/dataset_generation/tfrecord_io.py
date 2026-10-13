# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read DeepMind MeshGraphNets tfrecords without TensorFlow.

Each record is a tf.train.Example whose features are raw byte strings; meta.json
gives the dtype and shape of every field. Reading stops cleanly at a truncated
last record, so a partial download (HTTP range request) can be used directly.
"""

from __future__ import annotations

import json
import struct

import numpy as np
from tfrecord import example_pb2


def iter_records(path: str):
    """Yield the raw bytes of each complete record; stop at a truncated one."""
    with open(path, "rb") as f:
        while True:
            header = f.read(12)  # uint64 length + uint32 length-crc
            if len(header) < 12:
                return
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            footer = f.read(4)  # uint32 data-crc
            if len(data) < length or len(footer) < 4:
                return  # partial download: last record is incomplete
            yield data


def iter_trajectories(path: str, meta_path: str, limit: int | None = None):
    """Yield one dict of numpy arrays per trajectory (fields reshaped per meta.json)."""
    meta = json.load(open(meta_path))
    for i, raw in enumerate(iter_records(path)):
        if limit is not None and i >= limit:
            return
        ex = example_pb2.Example()
        ex.ParseFromString(raw)
        feats = ex.features.feature
        out = {}
        for name, spec in meta["features"].items():
            arr = np.frombuffer(feats[name].bytes_list.value[0], dtype=spec["dtype"])
            out[name] = arr.reshape(spec["shape"])
        yield out
