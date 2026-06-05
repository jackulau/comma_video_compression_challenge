#!/usr/bin/env python
"""Fast faithful dev-eval (MPS): score a checkpoint the way the real eval would.

Pipeline mirrors the contest path:
  ckpt -> codec.pack (real archive bytes) -> codec.unpack (lossy dequant sd+latents)
       -> decoder -> recon @384x512 -> bicubic up to 874x1164
       -> Scorer (real DistortionNet, which bilinear-downsamples back to 512x384)
Reports posenet/segnet/rate and the full contest score. Only drift vs evaluate.sh
is CPU-vs-MPS decode (small) + a small zip-container constant.

Usage: dev_eval.py --ckpt work/ckpt/d2_full.pt [--bits-w 8 --bits-l 8 --subset 600]
"""
import argparse

import torch
import torch.nn.functional as F

from common import (CAM_H, CAM_W, NET_H, NET_W, ORIG_BYTES, HNeRVDecoder,
                    Scorer, gt_pairs_net, pick_device)
import codec

ZIP_OVERHEAD = 200   # ~ZIP_STORED local/central headers for 2 members + meta.json bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bits-w", type=int, default=8)
    ap.add_argument("--bits-l", type=int, default=8)
    ap.add_argument("--subset", type=int, default=600)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    dev = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu")
    latent_dim = ck.get("latent_dim", 28); base_channels = ck.get("base_channels", 36)

    # real archive bytes + the exact lossy weights the decoder will see
    blob = codec.pack(ck["decoder"], ck["latents"], bits_w=args.bits_w, bits_l=args.bits_l)
    sd, latents = codec.unpack(blob)
    archive_bytes = len(blob) + ZIP_OVERHEAD

    dec = HNeRVDecoder(latent_dim=latent_dim, base_channels=base_channels).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in sd.items()})
    latents = latents.to(dev)

    gt = gt_pairs_net(device=dev)
    n = min(args.subset, gt.shape[0])
    scorer = Scorer(dev)

    recon_hwc = torch.empty(n, 2, NET_H, NET_W, 3)
    with torch.inference_mode():
        for i in range(0, n, 16):
            end = min(i + 16, n)
            z = latents[i:end]
            out = dec(z)                                          # (B,2,3,384,512)
            B = out.shape[0]
            up = F.interpolate(out.reshape(B * 2, 3, NET_H, NET_W), size=(CAM_H, CAM_W),
                               mode="bicubic", align_corners=False).clamp(0, 255).round()
            down = F.interpolate(up, size=(NET_H, NET_W), mode="bilinear",
                                 align_corners=False)             # simulate eval's resize
            recon_hwc[i:end] = down.reshape(B, 2, 3, NET_H, NET_W).permute(0, 1, 3, 4, 2).cpu()

    pd, sd_ = scorer.distortion(gt[:n], recon_hwc.to(dev))
    score, rate = Scorer.score(pd, sd_, archive_bytes)
    print(f"[dev_eval] bits_w={args.bits_w} bits_l={args.bits_l} subset={n}")
    print(f"  posenet={pd:.6f}  segnet={sd_:.6f}  archive={archive_bytes:,}B  rate={rate:.6f}")
    print(f"  100*seg={100*sd_:.4f}  sqrt(10*pose)={(10*pd)**0.5:.4f}  25*rate={25*rate:.4f}")
    print(f"  SCORE={score:.4f}   (#1=0.1921, baseline=4.46)")


if __name__ == "__main__":
    main()
