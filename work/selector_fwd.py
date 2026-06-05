#!/usr/bin/env python
"""Forward-only per-pair selector (memory-light) — extends FEC6 to frame-1/segnet.

FEC6 perturbs only frame-0 (posenet-safe, segnet-blind). We also offer frame-1
candidates that can flip segnet argmax toward GT. For each pair we forward-score
(inference only, no graphs) a small candidate set and keep the one that minimizes
THAT pair's scored distortion (100*seg_i + sqrt-contrib of pose_i). Records per-pair
choice + the net gain vs the bit cost. No GPU, no training, minimal memory.
"""
import numpy as np
import torch

from common import HNeRVDecoder, Scorer, chw_pairs_to_hwc, gt_pairs_net, pick_device
import train_eval_aware as T

ARCHIVE_BYTES = 178_517
ORIG = 37_545_489


def build_candidates(dev=None):
    """Identity + per-frame {RGB/luma bias, 1px roll}. MUST match inflate.build_candidates.
    Returns (frame_idx, op, params): op 'bias' -> rgb tuple; op 'roll' -> (dx,dy)."""
    cands = [(-1, "id", (0, 0, 0))]
    biases = [(L, L, L) for L in (-4, -2, -1, 1, 2, 4)] + \
             [(2, -1, -1), (-2, 1, 1), (0, 1, -1), (0, -1, 1), (4, -2, -2), (-4, 2, 2)]
    rolls = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
    for fidx in (0, 1):                                  # frame-0 (posenet) AND frame-1 (segnet)
        for b in biases:
            cands.append((fidx, "bias", b))
        for dxy in rolls:
            cands.append((fidx, "roll", dxy))
    return cands


def apply_cand(frame, op, params):
    """frame:(...,3,H,W) -> transformed. op 'bias'|'roll'. Matches inflate."""
    if op == "bias":
        b = torch.tensor(params, dtype=torch.float, device=frame.device).view(3, 1, 1)
        return (frame + b).clamp(0, 255)
    if op == "roll":
        dx, dy = params
        return torch.roll(frame, shifts=(dy, dx), dims=(-2, -1))
    return frame


@torch.inference_mode()
def main():
    dev = pick_device("mps")
    ck = torch.load("work/base/pr_base.pt", map_location=dev)
    dec = HNeRVDecoder(latent_dim=ck["latent_dim"], base_channels=ck["base_channels"]).to(dev).eval()
    dec.load_state_dict({k: v.to(dev) for k, v in ck["decoder"].items()})
    latents = ck["latents"].to(dev)
    scorer = Scorer(dev); net = scorer.net
    N = 600
    seg_tgt, pose_tgt = T.precompute_targets(scorer, gt_pairs_net(device=dev))
    seg_tgt = seg_tgt.to(dev); pose_tgt = pose_tgt.to(dev)
    cands = build_candidates(dev)

    def pair_dist(frames):  # (B,2,3,384,512) -> per-pair (pose_mse, seg_disagree)
        r = chw_pairs_to_hwc(frames.clamp(0, 255))
        pose = net.posenet(T.posenet_in_grad(r))["pose"][..., :6]
        seg = net.segnet(T.segnet_in_grad(r)).argmax(1)
        return pose, seg

    chosen = np.zeros(N, dtype=np.int32)
    base_pd = base_sd = sel_pd = sel_sd = 0.0
    BS = 8
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        z = latents[sl]
        base = dec(z).clamp(0, 255)                      # (b,2,3,384,512)
        b = base.shape[0]
        pt = pose_tgt[sl]; st = seg_tgt[sl]
        # per-candidate per-pair scored distortion contribution
        best = torch.full((b,), 1e9, device=dev); best_c = torch.zeros(b, dtype=torch.long, device=dev)
        p0, s0 = pair_dist(base)
        base_pd += (p0 - pt).pow(2).mean(1).sum().item()
        base_sd += (s0 != st).float().mean(dim=(1, 2)).sum().item()
        for ci, (fidx, op, params) in enumerate(cands):
            cand = base.clone()
            if fidx >= 0:
                cand[:, fidx] = apply_cand(cand[:, fidx], op, params)
            p, s = pair_dist(cand)
            pose_term = (p - pt).pow(2).mean(1)                      # per pair
            seg_term = (s != st).float().mean(dim=(1, 2))
            cost = 100 * seg_term + (10 * pose_term).clamp_min(1e-12).sqrt()
            upd = cost < best
            best = torch.where(upd, cost, best); best_c = torch.where(upd, torch.full_like(best_c, ci), best_c)
        # recompute chosen pair distortions
        for j in range(b):
            ci = best_c[j].item(); chosen[i + j] = ci
        # apply chosen, accumulate
        cand = base.clone()
        for j in range(b):
            fidx, op, params = cands[best_c[j].item()]
            if fidx >= 0:
                cand[j, fidx] = apply_cand(cand[j, fidx], op, params)
        p, s = pair_dist(cand)
        sel_pd += (p - pt).pow(2).mean(1).sum().item()
        sel_sd += (s != st).float().mean(dim=(1, 2)).sum().item()
        del base, cand
        if i % 80 == 0:
            print(f"  pairs {i}/{N}", flush=True)

    base_pd /= N; base_sd /= N; sel_pd /= N; sel_sd /= N
    s_base = 100 * base_sd + (10 * base_pd) ** 0.5 + 25 * ARCHIVE_BYTES / ORIG
    # bit cost: per-pair choice over len(cands) modes, entropy-coded (~ identity dominates)
    vals, cnts = np.unique(chosen, return_counts=True); p = cnts / cnts.sum()
    H = float(-(p * np.log2(p)).sum()); sel_bytes = int(np.ceil(H * N / 8)) + 64
    s_sel = 100 * sel_sd + (10 * sel_pd) ** 0.5 + 25 * (ARCHIVE_BYTES + sel_bytes) / ORIG
    print(f"\n[base]     posenet={base_pd:.6f} segnet={base_sd:.6f}  score={s_base:.4f}")
    print(f"[selected] posenet={sel_pd:.6f} segnet={sel_sd:.6f}  score={s_sel:.4f}  (+{sel_bytes}B, {H:.2f}b/pair)")
    print(f"=> delta {s_sel - s_base:+.5f}  ({'WIN' if s_sel < s_base else 'no gain'})  non-id pairs: {(chosen!=0).sum()}/{N}")
    print(f"[MPS proxy; #1 CPU=0.1921. delta is what matters, transfers to CPU axis]")
    np.save("work/base/selector_choices.npy", chosen)


if __name__ == "__main__":
    main()
