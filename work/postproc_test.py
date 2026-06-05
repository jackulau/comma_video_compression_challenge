#!/usr/bin/env python
"""Test 0-bit deterministic inflate post-processing on the existing #1 archive.

Rules: only NN artifacts count toward rate. A fixed image transform in inflate.py
is code -> 0 bits. The inflate maps decoder-384x512 -> raw-874x1164; the eval then
bilinear-downsamples 874->384. We search resample/sharpen options that make that
round-trip score better than plain bicubic -> a FREE distortion reduction on the
existing archive (no GPU, no rate cost).

Measures segnet+posenet (full 600, MPS) for each variant vs the bicubic baseline.
"""
import torch
import torch.nn.functional as F

from common import (CAM_H, CAM_W, NET_H, NET_W, HNeRVDecoder, Scorer,
                    chw_pairs_to_hwc, gt_pairs_net, pick_device)

ARCHIVE_BYTES = 178_517


def unsharp(x, amount, radius=1.0):
    """x:(B,3,H,W). Gaussian unsharp mask."""
    k = 2 * int(radius * 2) + 1
    ax = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * radius ** 2)); g = (g / g.sum()).to(x.dtype)
    kx = g.view(1, 1, 1, k).repeat(x.shape[1], 1, 1, 1)
    ky = g.view(1, 1, k, 1).repeat(x.shape[1], 1, 1, 1)
    blur = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), kx, groups=x.shape[1])
    blur = F.conv2d(F.pad(blur, (0, 0, k // 2, k // 2), mode="reflect"), ky, groups=x.shape[1])
    return (x + amount * (x - blur)).clamp(0, 255)


def to_raw_then_net(out384, mode, sharp=0.0):
    """out384:(B*2,3,384,512) -> upsample to 874x1164 (mode/sharpen) -> downsample 384x512 (eval's bilinear)."""
    up = F.interpolate(out384, size=(CAM_H, CAM_W), mode=mode,
                       align_corners=False if mode != "nearest" else None).clamp(0, 255)
    if sharp:
        up = unsharp(up, sharp)
    up = up.round()                                          # uint8 cast in real inflate
    return F.interpolate(up, size=(NET_H, NET_W), mode="bilinear", align_corners=False)


def score_variant(dec, latents, gt, scorer, dev, mode, sharp, n):
    rec = torch.empty(n, 2, NET_H, NET_W, 3)
    with torch.inference_mode():
        for i in range(0, n, 16):
            z = latents[i:min(i + 16, n)]
            out = dec(z).clamp(0, 255); B = out.shape[0]
            down = to_raw_then_net(out.reshape(B * 2, 3, NET_H, NET_W), mode, sharp)
            rec[i:min(i + 16, n)] = chw_pairs_to_hwc(down.reshape(B, 2, 3, NET_H, NET_W)).cpu()
    pd, sd = scorer.distortion(gt[:n], rec.to(dev))
    score, rate = Scorer.score(pd, sd, ARCHIVE_BYTES)
    return score, pd, sd


def main():
    dev = pick_device("mps")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev)
    N = 150
    gt = gt_pairs_net(device=dev)[:N]

    variants = [("bicubic", 0.0), ("bilinear", 0.0), ("bicubic", 0.3), ("bicubic", 0.6),
                ("bicubic", 1.0), ("bilinear", 0.5), ("bilinear", 1.0), ("nearest", 0.0)]
    print("variant            score(MPS)  posenet    segnet   (MPS ~+0.03 vs CPU; #1=0.1921 CPU)")
    base = None
    for mode, sharp in variants:
        try:
            sc, pd, sd = score_variant(dec, latents, gt, scorer, dev, mode, sharp, N)
            tag = f"{mode}+sharp{sharp}"
            if base is None and mode == "bicubic" and sharp == 0.0:
                base = sc
            d = "" if base is None else f"  d={sc-base:+.4f}"
            print(f"{tag:18s} {sc:.4f}   {pd:.6f}  {sd:.6f}{d}", flush=True)
        except Exception as e:
            print(f"{mode}+sharp{sharp}: FAIL {str(e)[:50]}", flush=True)


if __name__ == "__main__":
    main()
