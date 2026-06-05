#!/usr/bin/env python
"""Segnet lever: per-pair frame-1 bias, CPU-optimized against segnet+posenet.

Companion to selector_cpu.py (frame-0/posenet). SegNet scores frame-1's argmax; a
uniform color bias on frame-1 can correct a systematic cast that flips boundary
argmax pixels. We optimize on the CPU axis (transfers) and minimize the full per-pair
cost 100*segnet_i + sqrt-contrib(posenet_i), so it cannot trade segnet for posenet
damage. Bias is roundtrip-invariant. Forward-only, memory-light.

Independent of the frame-0 selector (different frame) -> the two stack at inflate.
Run with --roundtrip to optimize against the exact 384->874->512 eval path.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import (CAM_H, CAM_W, NET_H, NET_W, HNeRVDecoder, Scorer,
                    chw_pairs_to_hwc, gt_pairs_net)
import train_eval_aware as T

ROUNDTRIP = "--roundtrip" in sys.argv


def build_f1_biases():
    """frame-1 candidates. MUST match the inflate's list."""
    biases = [(0, 0, 0)]
    for L in (-3, -2, -1, 1, 2, 3):
        biases.append((L, L, L))
    for r, g, b in [(2, -1, -1), (-2, 1, 1), (0, 1, -1), (0, -1, 1), (1, 1, -2), (-1, -1, 2)]:
        biases.append((r, g, b))
    return biases                                       # 13 candidates


def _rt(pair):
    C = pair.shape[0]
    up = F.interpolate(pair.reshape(C * 2, 3, NET_H, NET_W), size=(CAM_H, CAM_W),
                       mode="bicubic", align_corners=False).clamp(0, 255).round()
    dn = F.interpolate(up, size=(NET_H, NET_W), mode="bilinear", align_corners=False)
    return dn.reshape(C, 2, 3, NET_H, NET_W)


def main():
    dev = torch.device("cpu")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev); net = scorer.net
    gt = gt_pairs_net(device=dev)
    N = gt.shape[0]
    # apply the frame-0 posenet selector first if present (stack)
    f0choices = None
    try:
        f0choices = np.load("work/base/selector_choices_cpu.npy")
        from selector_cpu import build_f0_biases
        f0b = build_f0_biases()
    except Exception:
        pass
    biases = build_f1_biases()
    bten = torch.tensor(biases, dtype=torch.float).view(len(biases), 1, 3, 1, 1)

    choices = np.zeros(N, dtype=np.uint8)
    base_c = sel_c = 0.0
    for i in range(N):
        with torch.inference_mode():
            g = gt[i:i + 1]
            pin, sin = net.preprocess_input(g)
            pose_gt = net.posenet(pin)["pose"][..., :6]
            seg_gt = net.segnet(sin).argmax(1)                               # (1,384,512)
            base = dec(latents[i:i + 1]).clamp(0, 255)
            if f0choices is not None:                                        # stack frame-0 bias
                r, gg, b = f0b[int(f0choices[i])]
                base[:, 0] = (base[:, 0] + torch.tensor([r, gg, b], dtype=torch.float).view(1, 3, 1, 1)).clamp(0, 255)
            f1 = (base[:, 1:2] + bten).clamp(0, 255)
            f0 = base[:, 0:1].expand(len(biases), 1, 3, 384, 512)
            cand = torch.cat([f0, f1], 1)
            if ROUNDTRIP:
                cand = _rt(cand)
            r = chw_pairs_to_hwc(cand)
            pin, sin = net.preprocess_input(r)
            pose = net.posenet(pin)["pose"][..., :6]
            seg = net.segnet(sin).argmax(1)
            seg_d = (seg != seg_gt).float().mean(dim=(1, 2))                  # (C,)
            pose_d = (pose - pose_gt).pow(2).mean(1)
            cost = 100 * seg_d + (10 * pose_d).clamp_min(1e-12).sqrt()
            best = int(cost.argmin().item())
            choices[i] = best
            base_c += cost[0].item(); sel_c += cost[best].item()
        if i % 60 == 0:
            print(f"  pair {i}/{N}  base_cost={base_c/(i+1):.5f} sel_cost={sel_c/(i+1):.5f}", flush=True)
    print(f"\n[CPU axis] frame-1 selector: base_cost={base_c/N:.5f} sel_cost={sel_c/N:.5f} "
          f"delta {(sel_c-base_c)/N:+.5f}  non-id {(choices!=0).sum()}/{N}")
    np.save("work/base/selector_choices_seg.npy", choices)
    print("saved work/base/selector_choices_seg.npy", flush=True)
    import os
    os._exit(0)                                          # force-exit: torch teardown hangs on the thrashed box


if __name__ == "__main__":
    main()
