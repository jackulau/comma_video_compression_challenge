#!/usr/bin/env python
"""D2+D4 merged: eval-aware HNeRV training — optimize the ACTUAL score terms.

Finding from dev_eval: pure L1 leaves segnet disagreement ~0.5 (random). The
top solutions train against the evaluator. So we precompute the fixed GT targets
once (SegNet argmax labels on the last frame of each pair; PoseNet pose[:6] on
each pair) and minimize, per pair:

    loss = w_seg * CE(segnet(recon_last), gt_seg_label)
         + w_pose * MSE(posenet(recon_pair)[:6], gt_pose)
         + w_recon * L1(recon, gt)            # keeps images sane / regularizes

CE drives the recon argmax to match GT (== minimizing segnet_dist). PoseNet MSE
IS posenet_dist (differentiable, exact). A short recon-only warmup stabilizes the
start. The frozen nets provide gradients to the decoder+latents.

Outputs work/ckpt/<tag>.pt. Validate with dev_eval.py (faithful, includes the
inflate up/down round-trip + real archive bytes).
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

from common import (HERE, NET_H, NET_W, HNeRVDecoder, Scorer, chw_pairs_to_hwc,
                    gt_pairs_net, n_params, pick_device)


class FakeQuant(nn.Module):
    """Per-tensor symmetric fake-quant with straight-through estimator (QAT).

    Matches codec.quantize_symmetric exactly (scale = max|w| / qmax), so the
    weights the decoder sees in training == what the codec emits at pack time.
    Lets the codec drop to low bit-widths (4) without a distortion cliff.
    """
    def __init__(self, bits):
        super().__init__()
        self.qmax = (1 << (bits - 1)) - 1

    def forward(self, w):
        scale = w.detach().abs().max() / self.qmax + 1e-12
        wq = torch.round(w / scale).clamp(-self.qmax, self.qmax) * scale
        return w + (wq - w).detach()                    # STE


def add_qat(decoder, bits):
    for m in decoder.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            parametrize.register_parametrization(m, "weight", FakeQuant(bits))


def clean_state_dict(decoder):
    """state_dict with original (pre-fake-quant) weights, keys matching a plain decoder.
    Works for both QAT and non-QAT runs (passthrough when not parametrized)."""
    out = {}
    for k, v in decoder.state_dict().items():
        if k.endswith(".parametrizations.weight.original"):
            out[k.replace(".parametrizations.weight.original", ".weight")] = v
        elif ".parametrizations." in k:
            continue
        else:
            out[k] = v
    return out

CKPT = HERE / "ckpt"; CKPT.mkdir(exist_ok=True)
CACHE = HERE / "cache"


# Grad-enabled mirrors of modules.py preprocessing. The repo's rgb_to_yuv6 is
# @torch.no_grad (detaches PoseNet path) and SegNet's last-frame slice is
# non-contiguous (its internal .view breaks on backward). These reproduce the
# exact math with gradients intact, for the training loss only. The real eval
# (separate process) uses the untouched modules.py.
def _yuv6_grad(rgb):                                     # rgb: (B,3,H,W) [0,255]
    H, W = rgb.shape[-2], rgb.shape[-1]
    H2, W2 = H // 2, W // 2
    rgb = rgb[..., :, :2 * H2, :2 * W2]
    R, G, B = rgb[..., 0, :, :], rgb[..., 1, :, :], rgb[..., 2, :, :]
    Y = (R * 0.299 + G * 0.587 + B * 0.114).clamp(0, 255)
    U = ((B - Y) / 1.772 + 128.0).clamp(0, 255)
    V = ((R - Y) / 1.402 + 128.0).clamp(0, 255)
    U_sub = (U[..., 0::2, 0::2] + U[..., 1::2, 0::2] + U[..., 0::2, 1::2] + U[..., 1::2, 1::2]) * 0.25
    V_sub = (V[..., 0::2, 0::2] + V[..., 1::2, 0::2] + V[..., 0::2, 1::2] + V[..., 1::2, 1::2]) * 0.25
    y00, y10 = Y[..., 0::2, 0::2], Y[..., 1::2, 0::2]
    y01, y11 = Y[..., 0::2, 1::2], Y[..., 1::2, 1::2]
    return torch.stack([y00, y10, y01, y11, U_sub, V_sub], dim=-3)


def posenet_in_grad(r):                                  # r: (B,2,H,W,3) [0,255], any H,W
    B, T, H, W = r.shape[0], r.shape[1], r.shape[2], r.shape[3]
    x = r.permute(0, 1, 4, 2, 3).reshape(B * T, 3, H, W)
    x = F.interpolate(x, size=(NET_H, NET_W), mode="bilinear")   # matches modules
    yuv = _yuv6_grad(x)                                  # (B*T,6,192,256)
    return yuv.reshape(B, T * 6, yuv.shape[-2], yuv.shape[-1])


def segnet_in_grad(r):                                   # r: (B,2,H,W,3) [0,255], any H,W
    x = r[:, -1].permute(0, 3, 1, 2)                      # last frame (B,3,H,W)
    return F.interpolate(x, size=(NET_H, NET_W), mode="bilinear").contiguous()


def roundtrip(recon):
    """Simulate the inflate->eval resample: 384x512 -> 874x1164 (bicubic) -> back.
    Returns recon at camera res (B,2,3,874,1164); the grad preprocessing then
    bilinear-downsamples to 384x512, exactly matching the scored path."""
    from common import CAM_H, CAM_W
    B = recon.shape[0]
    up = F.interpolate(recon.reshape(B * 2, 3, NET_H, NET_W), size=(CAM_H, CAM_W),
                       mode="bicubic", align_corners=False)
    return up.reshape(B, 2, 3, CAM_H, CAM_W)


def precompute_targets(scorer, gt, bs=16):
    """gt:(N,2,384,512,3)[0,255]. Returns seg_labels:(N,384,512) long, pose:(N,6)."""
    cache_f = CACHE / "gt_targets_u8.pt"
    if cache_f.exists():
        d = torch.load(cache_f, map_location="cpu")
        return d["seg"].long(), d["pose"].float()
    net = scorer.net
    segs, poses = [], []
    with torch.inference_mode():
        for i in range(0, gt.shape[0], bs):
            g = gt[i:i + bs].to(scorer.device)
            pin, sin = net.preprocess_input(g)
            segs.append(net.segnet(sin).argmax(1).to(torch.uint8).cpu())   # (b,384,512), 5 classes
            poses.append(net.posenet(pin)["pose"][..., :6].cpu())          # (b,6)
    seg = torch.cat(segs); pose = torch.cat(poses)
    torch.save({"seg": seg, "pose": pose}, cache_f)
    return seg.long(), pose.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--latent-dim", type=int, default=28)
    ap.add_argument("--base-channels", type=int, default=36)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--w-seg", type=float, default=1.0)
    ap.add_argument("--w-pose", type=float, default=0.02)
    ap.add_argument("--w-recon", type=float, default=0.02)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="ea")
    ap.add_argument("--init", default="")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--qat-bits", type=int, default=0, help="0=off; else QAT fake-quant decoder weights to N bits")
    ap.add_argument("--roundtrip", action="store_true", help="train through the inflate up/down resample (matches eval)")
    ap.add_argument("--freeze-decoder", action="store_true", help="per-pair latent polish: optimize only latents, decoder frozen")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--bf16", action="store_true", default=True, help="bf16 autocast on net forwards (MPS speedup)")
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--muon", action="store_true", help="Muon optimizer for decoder 2D+ weights (Adam for 1D+latents)")
    ap.add_argument("--muon-lr", type=float, default=0.02)
    args = ap.parse_args()
    if args.quick:
        args.steps, args.warmup = 80, 20

    dev = pick_device(args.device)
    print(f"device={dev} steps={args.steps} warmup={args.warmup} batch={args.batch} "
          f"w_seg={args.w_seg} w_pose={args.w_pose} w_recon={args.w_recon}", flush=True)

    gt = gt_pairs_net(device="cpu")                     # (600,2,384,512,3) — keep on CPU
    gt_chw = gt.permute(0, 1, 4, 2, 3).contiguous()     # CPU; batch moved to dev per-step (memory)
    n = gt.shape[0]
    scorer = Scorer(dev)
    seg_tgt, pose_tgt = precompute_targets(scorer, gt)
    # seg_tgt/pose_tgt stay on CPU; batch moved to dev per-step (keeps MPS resident low)
    print(f"precomputed targets: seg{tuple(seg_tgt.shape)} pose{tuple(pose_tgt.shape)}", flush=True)

    dec = HNeRVDecoder(latent_dim=args.latent_dim, base_channels=args.base_channels).to(dev)
    latents = nn.Parameter(0.01 * torch.randn(n, args.latent_dim, device=dev))
    if args.init:
        ck = torch.load(args.init, map_location=dev)
        dec.load_state_dict(ck["decoder"]); latents.data = ck["latents"].to(dev)
        print(f"warm-started from {args.init}", flush=True)
    if args.qat_bits:
        add_qat(dec, args.qat_bits)
        print(f"QAT enabled: fake-quant weights to {args.qat_bits} bits", flush=True)
    print(f"decoder params={n_params(dec):,}", flush=True)

    import math as _math
    if args.freeze_decoder:
        for p in dec.parameters():
            p.requires_grad_(False)
        args.warmup = 0                                  # decoder frozen -> no recon warmup
        opts = [torch.optim.Adam([{"params": [latents], "lr": args.lr * 6}])]
        print("FREEZE-DECODER: per-pair latent polish (decoder frozen, latents only)", flush=True)
    elif args.muon:
        from muon import build_muon_adam
        muon, adam = build_muon_adam(dec, latents, muon_lr=args.muon_lr, adam_lr=args.lr)
        opts = [muon, adam]
        print(f"MUON: 2D+ decoder weights via Muon (lr={args.muon_lr}), 1D+latents via Adam (lr={args.lr})", flush=True)
    else:
        opts = [torch.optim.Adam([{"params": dec.parameters(), "lr": args.lr},
                                  {"params": [latents], "lr": args.lr * 4}])]
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]   # cosine-scaled manually

    def set_cosine_lr(step):
        scale = 0.5 * (1 + _math.cos(_math.pi * min(step, args.steps) / args.steps))
        for o, bl in zip(opts, base_lrs):
            for g, lr0 in zip(o.param_groups, bl):
                g["lr"] = lr0 * scale
    net = scorer.net
    t0 = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, n, (args.batch,))        # CPU idx (gt_chw/targets are CPU)
        recon = dec(latents[idx.to(dev)])               # (B,2,3,384,512) [0,255]
        l1 = F.l1_loss(recon, gt_chw[idx].to(dev))
        if step < args.warmup:
            loss = l1
        else:
            rc = recon.clamp(0, 255)
            if args.roundtrip:
                rc = roundtrip(rc)                       # (B,2,3,874,1164) match eval resample
            r = chw_pairs_to_hwc(rc)                      # (B,2,H,W,3)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=args.bf16):
                seg_logits = net.segnet(segnet_in_grad(r))   # (B,5,384,512)
                pose = net.posenet(posenet_in_grad(r))["pose"][..., :6]
                seg_ce = F.cross_entropy(seg_logits, seg_tgt[idx].to(dev))
                pose_mse = F.mse_loss(pose.float(), pose_tgt[idx].to(dev))
            loss = args.w_seg * seg_ce + args.w_pose * pose_mse + args.w_recon * l1
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        set_cosine_lr(step)
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            msg = f"  step {step:5d}  loss {loss.item():.4f}"
            if step >= args.warmup:
                msg += f"  seg_ce {seg_ce.item():.4f}  pose_mse {pose_mse.item():.3f}"
            print(msg + f"  {(time.time()-t0):.0f}s", flush=True)
        if args.save_every and step > 0 and step % args.save_every == 0:
            torch.save({"decoder": clean_state_dict(dec), "latents": latents.detach().cpu(),
                        "latent_dim": args.latent_dim, "base_channels": args.base_channels,
                        "qat_bits": args.qat_bits, "step": step}, CKPT / f"{args.tag}.pt")

    # full self-eval (all pairs, MPS, no codec) for a quick read
    with torch.no_grad():
        rec = torch.empty(n, 2, NET_H, NET_W, 3)
        for i in range(0, n, 16):
            rec[i:i + 16] = chw_pairs_to_hwc(dec(latents[i:i + 16]).clamp(0, 255)).cpu()
    pd, sd = scorer.distortion(gt, rec)   # both CPU; Scorer moves per-batch to dev
    print(f"[SELF-EVAL all {n}] posenet={pd:.5f} segnet={sd:.5f} "
          f"(100*seg={100*sd:.3f} sqrt(10*pose)={(10*pd)**0.5:.3f})", flush=True)
    torch.save({"decoder": clean_state_dict(dec), "latents": latents.detach().cpu(),
                "latent_dim": args.latent_dim, "base_channels": args.base_channels,
                "qat_bits": args.qat_bits, "posenet_dist": pd, "segnet_dist": sd},
               CKPT / f"{args.tag}.pt")
    print(f"saved {CKPT / (args.tag + '.pt')}", flush=True)


if __name__ == "__main__":
    main()
