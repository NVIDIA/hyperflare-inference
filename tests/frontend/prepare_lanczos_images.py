# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate CPU resize references with Transformers and torchvision; no model weights."""

import hashlib
import json
from pathlib import Path

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as F
from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize


def main():
    dimensions = [(1, 1), (32, 24), (24, 32), (42, 42), (70, 70), (91, 37),
                  (1792, 1792), (3600, 2400), (56, 896), (896, 56), (532, 980)]
    cases = [(w, h, 4096) for w, h in dimensions]
    cases += [(w, h, cap) for w, h in [(32, 24), (42, 42), (91, 37), (100000, 1)]
              for cap in [1, 2, 7]]
    geometry = []
    for width, height, cap in cases:
        out_height, out_width = smart_resize(height, width, patch_size=28, max_tokens=cap)
        geometry.append([width, height, cap, out_width, out_height])
    resizes = []
    for width, height, out_width, out_height in [(13, 9, 7, 5), (5, 4, 11, 8),
                                               (40, 30, 9, 12), (91, 37, 84, 28)]:
        image = ((torch.arange(width * height * 3, dtype=torch.int64) * 37 + 11) % 256)
        image = image.to(torch.uint8).reshape(height, width, 3).permute(2, 0, 1)
        hashes = {}
        for name, mode in [("bicubic", InterpolationMode.BICUBIC), ("lanczos", InterpolationMode.LANCZOS)]:
            resized = F.resize(image, [out_height, out_width], interpolation=mode, antialias=True)
            raw = resized.permute(1, 2, 0).contiguous().numpy().tobytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
        resizes.append({"shape": [width, height, out_width, out_height], **hashes})
    target = Path(__file__).with_name("lanczos_images.json")
    target.write_text(json.dumps({"geometry": geometry, "resizes": resizes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
