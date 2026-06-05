#!/usr/bin/env python
"""D2: train an HNeRV decoder + per-pair latents to overfit videos/0.mkv.

MVP loss = reconstruction at NET resolution (the only res the score sees).
Hooks for D4 eval-aware loss (differentiable PoseNet MSE + SegNet class-agreement
surrogate) are included behind --eval-aware so the same loop serves later phases.

Outputs a checkpoint (decoder state_dict + latents) under work/ckpt/.
Run with --quick for a fast pipeline smoke test (the D2 verify).
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (HERE, N_PAIRS, NET_H, NET_W, HNeRVDecoder, Scorer,
                    chw_pairs_to_hwc, gt_pairs_net, n_params, pick_device)

CKPT = HERE / "ckpt"
CKPT.mkdir(exist_ok=True)


def recon_loss(recon, target):
    """recon,target: (B,2,3,H,W) in [0,255]. L1 + a light high-freq (grad) term."""
    l1 = F.l1_loss(recon, target)
    # gradient (edge) match helps segnet boundaries — the thing it actually scores
    def grad(x):
        gx = x[..., :, 1:] - x[..., :, :-1]
        gy = x[..., 1:, :] - x[..., :-1, :]
        return gx, gy
    rgx, rgy = grad(recon); tgx, tgy = grad(target)
    edge = F.l1_loss(rgx, tgx) + F.l1_loss(rgy, tgy)
    return l1 + 0.5 * edge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--latent-dim", type=int, default=28)
    ap.add_argument("--base-channels", type=int, default=36)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--eval-aware", action="store_true", help="add differentiable distortion loss (D4)")
    ap.add_argument("--eval-aware-w", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true", help="tiny run: validate pipeline + print score")
    ap.add_argument("--tag", type=str, default="d2")
    ap.add_argument("--save-every", type=int, default=2000, help="periodic checkpoint interval")
    ap.add_argument("--init", type=str, default="", help="optional checkpoint to warm-start from")
    args = ap.parse_args()

    if args.quick:
        args.steps = 150
    dev = pick_device(args.device)
    print(f"device={dev} steps={args.steps} latent_dim={args.latent_dim} base_ch={args.base_channels}")

    gt = gt_pairs_net(device=dev)                       # (600,2,384,512,3) float[0,255]
    gt_chw = gt.permute(0, 1, 4, 2, 3).contiguous()     # (600,2,3,384,512) target for decoder
    n = gt.shape[0]

    dec = HNeRVDecoder(latent_dim=args.latent_dim, base_channels=args.base_channels).to(dev)
    latents = nn.Parameter(0.01 * torch.randn(n, args.latent_dim, device=dev))
    if args.init:
        ck = torch.load(args.init, map_location=dev)
        dec.load_state_dict(ck["decoder"]); latents.data = ck["latents"].to(dev)
        print(f"warm-started from {args.init}")
    print(f"decoder params={n_params(dec):,}  latent params={latents.numel():,}")

    opt = torch.optim.Adam([{"params": dec.parameters(), "lr": args.lr},
                            {"params": [latents], "lr": args.lr * 3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)

    scorer = None
    if args.eval_aware and args.eval_aware_w > 0:
        scorer = Scorer(dev)

    t0 = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, n, (args.batch,), device=dev)
        recon = dec(latents[idx])                       # (B,2,3,384,512)
        loss = recon_loss(recon, gt_chw[idx])
        if scorer is not None:
            # differentiable distortion: PoseNet MSE (exact) + SegNet logit-KL surrogate
            g = gt[idx]; r = chw_pairs_to_hwc(recon.clamp(0, 255))
            pin_g, sin_g = scorer.net.preprocess_input(g)
            pin_r, sin_r = scorer.net.preprocess_input(r)
            po_g = scorer.net.posenet(pin_g)["pose"][..., :6]
            po_r = scorer.net.posenet(pin_r)["pose"][..., :6]
            pose_term = (po_g - po_r).pow(2).mean()
            seg_g = scorer.net.segnet(sin_g); seg_r = scorer.net.segnet(sin_r)
            seg_term = F.kl_div(F.log_softmax(seg_r, 1), F.softmax(seg_g, 1), reduction="batchmean")
            loss = loss + args.eval_aware_w * (pose_term + seg_term)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            print(f"  step {step:5d}  loss {loss.item():.4f}  {(time.time()-t0):.0f}s", flush=True)
        if args.save_every and step > 0 and step % args.save_every == 0:
            torch.save({"decoder": dec.state_dict(), "latents": latents.detach().cpu(),
                        "latent_dim": args.latent_dim, "base_channels": args.base_channels,
                        "step": step}, CKPT / f"{args.tag}.pt")

    # quick self-eval on a subset (MPS, relative metric)
    if scorer is None:
        scorer = Scorer(dev)
    sub = min(64, n)
    with torch.no_grad():
        recon_sub = dec(latents[:sub]).clamp(0, 255)
    pd, sd = scorer.distortion(gt[:sub], chw_pairs_to_hwc(recon_sub))
    # crude rate proxy: fp16 decoder + 8-bit latents (real codec applied in D3)
    proxy_bytes = n_params(dec) * 2 + latents.numel()
    sc, rate = Scorer.score(pd, sd, proxy_bytes)
    print(f"[SELF-EVAL subset={sub}] posenet={pd:.5f} segnet={sd:.5f} "
          f"proxy_rate={rate:.5f} proxy_score={sc:.4f}")

    out = CKPT / f"{args.tag}.pt"
    torch.save({"decoder": dec.state_dict(), "latents": latents.detach().cpu(),
                "latent_dim": args.latent_dim, "base_channels": args.base_channels,
                "posenet_dist": pd, "segnet_dist": sd}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
