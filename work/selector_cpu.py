#!/usr/bin/env python
"""Frame-0 selector — rolls/biases at 874 (post-upsample), CPU axis, exact eval path.

Key fixes vs goal001_bias (0.210) and the coarse roll@384 try:
  * The gap is POSENET (mine 0.000108 vs their 0.0000294); FEC6 uses ROLLS, not biases.
  * FEC6 rolls the 874x1164 frames (sub-pixel motion). Rolling at 384 is ~2.3x too coarse.
  * So we reconstruct EXACTLY like their inflate (dec -> bicubic up to 874 -> clamp.round),
    apply the frame-0 transform AT 874, then the eval's bilinear downscale to 512x384, and
    score posenet. This matches their reconstruction (segnet ~0.00056) AND their roll grain.

Per pair, pick the 874-space frame-0 transform minimizing posenet MSE. Frame-0 only
(segnet-invisible). Candidate list MUST match inflate_roll.build_f0_cands.
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import (CAM_H, CAM_W, NET_H, NET_W, HNeRVDecoder, Scorer,
                    chw_pairs_to_hwc, gt_pairs_net)
import train_eval_aware as T


def build_f0_cands():
    """(kind, params): 'bias'->(r,g,b); 'roll'->(dx,dy) at 874. MUST match inflate_roll."""
    c = [("bias", (0, 0, 0))]
    for L in (-2, -1, 1, 2):
        c.append(("bias", (L, L, L)))
    for rgb in [(2, -1, -1), (-2, 1, 1), (0, 1, -1), (0, -1, 1)]:
        c.append(("bias", rgb))
    for dx in (-3, -2, -1, 0, 1, 2, 3):
        for dy in (-3, -2, -1, 0, 1, 2, 3):
            if (dx, dy) != (0, 0):
                c.append(("roll", (dx, dy)))                  # 48 rolls at 874
    return c                                                  # 1 + 8 + 48 = 57


def apply_f0(frame, kind, params):
    if kind == "bias":
        b = torch.tensor(params, dtype=torch.float, device=frame.device).view(3, 1, 1)
        return (frame + b).clamp(0, 255)
    dx, dy = params
    return torch.roll(frame, shifts=(dy, dx), dims=(-2, -1))


def main():
    dev = torch.device("cpu")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev); net = scorer.net
    gt = gt_pairs_net(device=dev)
    N = gt.shape[0]
    cands = build_f0_cands()
    print(f"candidates={len(cands)} (rolls@874) pairs={N}", flush=True)

    choices = np.zeros(N, dtype=np.uint8)
    base_pd = sel_pd = 0.0
    for i in range(N):
        with torch.inference_mode():
            pose_gt = net.posenet(T.posenet_in_grad(gt[i:i + 1]))["pose"][..., :6]
            base = dec(latents[i:i + 1]).clamp(0, 255)                         # (1,2,3,384,512)
            up = F.interpolate(base.reshape(2, 3, NET_H, NET_W), size=(CAM_H, CAM_W),
                               mode="bicubic", align_corners=False).clamp(0, 255).round()  # (2,3,874,1164) = their recon
            f0_874, f1_874 = up[0], up[1]
            best = 0; best_d = None; bp = None
            # score in small candidate batches to bound memory (874 frames are big)
            for s in range(0, len(cands), 8):
                chunk = cands[s:s + 8]
                f0c = torch.stack([apply_f0(f0_874, k, p) for k, p in chunk], 0)  # (c,3,874,1164)
                f1c = f1_874.unsqueeze(0).expand(len(chunk), 3, CAM_H, CAM_W)
                pair874 = torch.stack([f0c, f1c], 1)                              # (c,2,3,874,1164)
                dn = F.interpolate(pair874.reshape(len(chunk) * 2, 3, CAM_H, CAM_W),
                                   size=(NET_H, NET_W), mode="bilinear", align_corners=False)
                dn = dn.reshape(len(chunk), 2, 3, NET_H, NET_W)
                pose = net.posenet(T.posenet_in_grad(chw_pairs_to_hwc(dn)))["pose"][..., :6]
                d = (pose - pose_gt).pow(2).mean(1)
                if s == 0:
                    bp = d[0].item()
                j = int(d.argmin().item())
                if best_d is None or d[j].item() < best_d:
                    best_d = d[j].item(); best = s + j
                del f0c, f1c, pair874, dn
            choices[i] = best
            base_pd += bp; sel_pd += best_d
        if i % 40 == 0:
            print(f"  pair {i}/{N}  base_pd={base_pd/(i+1):.7f} sel_pd={sel_pd/(i+1):.7f}", flush=True)

    base_pd /= N; sel_pd /= N
    print(f"\n[CPU exact-path, rolls@874] base posenet={base_pd:.7f} sel={sel_pd:.7f}")
    print(f"  sqrt(10*pose): {(10*base_pd)**.5:.5f} -> {(10*sel_pd)**.5:.5f}  (their #1 posenet=0.0000294 -> 0.01716)")
    print(f"  non-id {int((choices!=0).sum())}/{N}")
    np.save("work/base/selector_choices_cpu.npy", choices)
    print("saved work/base/selector_choices_cpu.npy", flush=True)
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
