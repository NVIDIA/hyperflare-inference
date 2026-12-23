# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import json
import struct

from ignition.preparation.checkpoint import _read_header


def test_read_header_accepts_f16_and_i16(tmp_path):
    """EXL3 and FP16 safetensors checkpoints store F16 scales/Hadamards and I16 trellis weights."""
    header = {
        "layer.suh": {"dtype": "F16", "shape": [8], "data_offsets": [0, 16]},
        "layer.trellis": {"dtype": "I16", "shape": [4, 4], "data_offsets": [16, 48]},
    }
    raw_header = json.dumps(header).encode("utf-8")
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"\x00" * 48)

    meta, tensors = _read_header(shard, "model.safetensors")
    assert meta.path == "model.safetensors"
    assert meta.tensor_count == 2
    assert tensors["layer.suh"].dtype == "F16"
    assert tensors["layer.suh"].nbytes == 16
    assert tensors["layer.trellis"].dtype == "I16"
    assert tensors["layer.trellis"].nbytes == 32
