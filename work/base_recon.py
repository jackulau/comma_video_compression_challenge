#!/usr/bin/env python
"""Validate the extracted #1 model + measure the frame-0 posenet headroom (no GPU).

(1) Load PR110/PR101 decoder+latents, reconstruct via our HNeRVDecoder, score the
    base (should be ~0.193 distortion — confirms our decoder matches theirs).
(2) Measure how far per-pair frame-0 optimization can cut posenet_dist (the lever):
    frame 0 of each pair is seen ONLY by PoseNet, so we can perturb it freely with
    zero SegNet cost. Gradient-optimize a free f0 on a few pairs -> the ceiling.
"""
import torch
import torch.nn.functional as F

from common import (CAM_H, CAM_W, NET_H, NET_W, ORIG_BYTES, HNeRVDecoder,
                    Scorer, chw_pairs_to_hwc, gt_pairs_net, pick_device)

ARCHIVE_BYTES = 178_517


def reconstruct(dec, latents, dev, n, roundtrip=True):
    rec = torch.empty(n, 2, NET_H, NET_W, 3)
    with torch.inference_mode():
        for i in range(0, n, 16):
            z = latents[i:min(i + 16, n)]
            out = dec(z).clamp(0, 255)                      # (B,2,3,384,512)
            B = out.shape[0]
            if roundtrip:
                up = F.interpolate(out.reshape(B * 2, 3, NET_H, NET_W), size=(CAM_H, CAM_W),
                                   mode="bicubic", align_corners=False).clamp(0, 255).round()
                out = F.interpolate(up, size=(NET_H, NET_W), mode="bilinear",
                                    align_corners=False).reshape(B, 2, 3, NET_H, NET_W)
            rec[i:min(i + 16, n)] = chw_pairs_to_hwc(out).cpu()
    return rec


def main():
    dev = pick_device("mps")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev)

    N = 600
    gt = gt_pairs_net(device=dev)[:N]
    rec = reconstruct(dec, latents, dev, N).to(dev)
    pd, sd = scorer.distortion(gt, rec)
    score, rate = Scorer.score(pd, sd, ARCHIVE_BYTES)
    print(f"[BASE recon, {N} pairs] posenet={pd:.6f} segnet={sd:.6f}")
    print(f"  100*seg={100*sd:.4f}  sqrt(10*pose)={(10*pd)**0.5:.4f}  25*rate={25*rate:.4f}  SCORE={score:.4f}")
    print(f"  (target: reproduce ~0.193; #1 w/FEC6 selector = 0.1921)")

    # --- frame-0 posenet headroom: free-optimize f0 on 8 pairs, decoder fixed ---
    print("\n[frame-0 headroom] optimizing free f0 on 8 pairs (decoder fixed):")
    import train_eval_aware as T
    seg_tgt, pose_tgt = T.precompute_targets(scorer, gt_pairs_net(device=dev))
    pose_tgt = pose_tgt.to(dev)
    idx = list(range(0, 600, 75))[:8]
    with torch.inference_mode():
        base = dec(latents[torch.tensor(idx, device=dev)]).clamp(0, 255)   # (8,2,3,384,512)
    f0 = base[:, 0:1].clone().requires_grad_(True)                          # optimize frame 0 only
    f1 = base[:, 1:2].detach()
    opt = torch.optim.Adam([f0], lr=2.0)
    pt = pose_tgt[torch.tensor(idx, device=dev)]
    for step in range(60):
        pair = torch.cat([f0, f1], 1).clamp(0, 255)
        r = chw_pairs_to_hwc(pair)
        pose = scorer.net.posenet(T.posenet_in_grad(r))["pose"][..., :6]
        loss = F.mse_loss(pose, pt)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"  base->optimized posenet_mse on 8 pairs: {loss.item():.6f}  "
          f"(base pair posenet ~{pd:.5f}); shows free-f0 ceiling")


if __name__ == "__main__":
    main()
