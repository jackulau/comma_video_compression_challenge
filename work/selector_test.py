#!/usr/bin/env python
"""Per-pair scorer-aware perturbation — the one open no-GPU lever (extends FEC6).

FEC6 perturbed only frame-0 (posenet-only, segnet-free). We jointly optimize a small
per-pair-per-frame RGB bias against BOTH terms (frame-1 -> segnet, both -> posenet),
measure the real distortion gain vs the bit cost. If net-positive, it's a no-GPU beat.

Decoder + latents fixed (the trained #1 model, no GPU). Only a tiny per-pair bias is
learned (6 params/pair) -> quantized + entropy-coded at inflate.
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import HNeRVDecoder, Scorer, chw_pairs_to_hwc, gt_pairs_net, pick_device
import train_eval_aware as T

ARCHIVE_BYTES = 178_517
ORIG = 37_545_489


def main():
    dev = pick_device("cpu")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev); net = scorer.net
    N = 32
    gt = gt_pairs_net(device=dev)[:N]
    seg_tgt, pose_tgt = T.precompute_targets(scorer, gt_pairs_net(device=dev))
    seg_tgt = seg_tgt.to(dev)[:N]; pose_tgt = pose_tgt.to(dev)[:N]

    # base reconstruction (direct 384, no roundtrip — light, bias transfers)
    base = torch.empty(N, 2, 3, 384, 512, device=dev)
    with torch.inference_mode():
        for i in range(0, N, 16):
            base[i:i + 16] = dec(latents[i:min(i + 16, N)]).clamp(0, 255)

    def score(frames):  # frames:(N,2,3,384,512) -> posenet,segnet over all N
        ps = ss = 0.0
        for i in range(0, N, 32):
            r = chw_pairs_to_hwc(frames[i:i + 32].clamp(0, 255))
            with torch.inference_mode():
                pose = net.posenet(T.posenet_in_grad(r))["pose"][..., :6]
                seg = net.segnet(T.segnet_in_grad(r)).argmax(1)
            ps += (pose - pose_tgt[i:i + 32]).pow(2).mean(1).sum().item()
            ss += (seg != seg_tgt[i:i + 32]).float().mean(dim=(1, 2)).sum().item()
        return ps / N, ss / N

    pd0, sd0 = score(base)
    s0 = 100 * sd0 + (10 * pd0) ** 0.5 + 25 * ARCHIVE_BYTES / ORIG
    print(f"[base]      posenet={pd0:.6f} segnet={sd0:.6f}  100seg={100*sd0:.4f} sqrtpose={(10*pd0)**.5:.4f}  score={s0:.4f}")

    # learn per-pair-per-frame RGB bias against w_seg*CE(f1) + w_pose*MSE(pose)
    bias = torch.zeros(N, 2, 3, 1, 1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([bias], lr=0.5)
    for step in range(60):
        tot = 0.0
        for i in range(0, N, 16):
            sl = slice(i, min(i + 60, N))
            pair = (base[sl] + bias[sl]).clamp(0, 255)
            r = chw_pairs_to_hwc(pair)
            pose = net.posenet(T.posenet_in_grad(r))["pose"][..., :6]
            seg = net.segnet(T.segnet_in_grad(r))
            loss = F.cross_entropy(seg, seg_tgt[sl]) + 0.02 * F.mse_loss(pose, pose_tgt[sl])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if step % 30 == 0 or step == 119:
            print(f"  opt step {step:3d}  loss {tot:.4f}", flush=True)

    with torch.no_grad():
        pert = (base + bias).clamp(0, 255)
    pd1, sd1 = score(pert)
    # bit cost: 6 params/pair, ~quantize to 4 bits -> 3 bytes/pair -> 1800B, entropy ~half
    extra = 1100
    s1 = 100 * sd1 + (10 * pd1) ** 0.5 + 25 * (ARCHIVE_BYTES + extra) / ORIG
    print(f"[perturbed] posenet={pd1:.6f} segnet={sd1:.6f}  100seg={100*sd1:.4f} sqrtpose={(10*pd1)**.5:.4f}  score={s1:.4f} (+{extra}B)")
    print(f"=> delta {s1-s0:+.4f}  ({'WIN' if s1<s0 else 'no gain'})  [direct-384 proxy; CPU axis is truth]")


if __name__ == "__main__":
    main()
