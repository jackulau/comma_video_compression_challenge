#!/usr/bin/env python
# SPDX-License-Identifier: MIT
"""Inflate-time decoder for goal-001 HNeRV submissions.

Reads DATA_DIR/{payload.bin, meta.json}, reconstructs frame pairs with the HNeRV
decoder, bicubic-upsamples NET (384x512) -> camera (874x1164), and writes
OUTPUT_DIR/<base>.raw = uint8 (N,874,1164,3). CPU + deterministic (leaderboard axis).

Usage: inflate.py DATA_DIR OUTPUT_DIR FILE_LIST
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from codec import unpack                      # noqa: E402
from decoder_rt import HNeRVDecoder           # noqa: E402

CAM_H, CAM_W = 874, 1164


def main():
    data_dir, output_dir, file_list = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.manual_seed(0)

    meta = json.loads((data_dir / "meta.json").read_text())
    payload = (data_dir / "payload.bin").read_bytes()
    sd, latents = unpack(payload)

    dec = HNeRVDecoder(latent_dim=meta["latent_dim"], base_channels=meta["base_channels"],
                       eval_size=tuple(meta["eval_size"])).to(device).eval()
    dec.load_state_dict(sd)
    latents = latents.to(device)
    n_pairs = latents.shape[0]

    names = [ln.strip() for ln in file_list.read_text().splitlines() if ln.strip()]
    base = names[0].rsplit(".", 1)[0] if names else "0"
    dst = output_dir / f"{base}.raw"

    bs = 16
    with torch.inference_mode(), open(dst, "wb") as f:
        for i in range(0, n_pairs, bs):
            z = latents[i:i + bs]
            out = dec(z)                                   # (B,2,3,384,512) [0,255]
            B = out.shape[0]
            out = out.reshape(B * 2, 3, *dec.eval_size)
            up = F.interpolate(out, size=(CAM_H, CAM_W), mode="bicubic", align_corners=False)
            up = up.clamp(0, 255).round().to(torch.uint8)  # (B*2,3,874,1164)
            up = up.permute(0, 2, 3, 1).contiguous()       # (B*2,874,1164,3)
            f.write(up.numpy().tobytes())
    print(f"inflated {n_pairs * 2} frames -> {dst}")


if __name__ == "__main__":
    main()
