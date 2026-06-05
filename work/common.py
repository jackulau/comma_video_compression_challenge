#!/usr/bin/env python
"""Shared infra for the HNeRV compression pipeline (goal 001).

Everything here is anchored to the EXACT eval contract in modules.py / frame_utils.py:
  - score = 100*segnet_dist + 25*rate + sqrt(10*posenet_dist)
  - both nets bilinear-resize input to (H=384, W=512) before scoring
  - SegNet scores only the LAST frame of each pair (argmax of 5 classes)
  - PoseNet scores ego-motion across the pair (YUV6, MSE of first 6 of 12 pose outputs)
  - inflate must emit raw uint8 (N, 874, 1164, 3)

We train the decoder to reconstruct frames at NET_SIZE (the only resolution the score sees);
at inflate time we bicubic-upsample NET_SIZE -> (874, 1164), matching prior HNeRV submissions.
"""
import os
import sys
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from frame_utils import camera_size, segnet_model_input_size, seq_len  # noqa: E402

# camera_size = (W=1164, H=874); segnet_model_input_size = (W=512, H=384)
CAM_W, CAM_H = camera_size
NET_W, NET_H = segnet_model_input_size          # 512, 384  (what the score actually sees)
N_PAIRS = 600
N_FRAMES = N_PAIRS * seq_len
ORIG_BYTES = 37_545_489                          # sum(videos/*) ; rate denominator
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def pick_device(prefer="mps"):
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer in ("mps", "auto") and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cuda" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Ground-truth frames, exactly as the eval decodes + sees them.
# We decode videos/0.mkv via the repo's AVVideoDataset path (yuv420_to_rgb),
# then bilinear-resize to NET (H=384,W=512) — identical to net preprocess —
# and cache to disk as uint8 (N, 384, 512, 3).
# ---------------------------------------------------------------------------
def _decode_full_frames():
    import av
    from frame_utils import yuv420_to_rgb
    path = str(ROOT / "videos" / "0.mkv")
    container = av.open(path)
    stream = container.streams.video[0]
    frames = []
    for frame in container.decode(stream):
        frames.append(yuv420_to_rgb(frame))   # (874,1164,3) uint8
    container.close()
    return frames


def load_gt_net(device=None, dtype=torch.float32):
    """GT frames resized to NET resolution (H=384,W=512), shape (N,384,512,3) float in [0,255].

    This is the precise target the score compares against (pre net-internal normalization).
    Cached to disk on first call.
    """
    cache_f = CACHE / f"gt_net_{NET_H}x{NET_W}.npy"
    if cache_f.exists():
        arr = np.load(cache_f)
    else:
        full = _decode_full_frames()
        arr = np.empty((len(full), NET_H, NET_W, 3), dtype=np.uint8)
        for i, f in enumerate(full):
            t = torch.from_numpy(f.numpy() if hasattr(f, "numpy") else np.asarray(f)).float()
            t = t.permute(2, 0, 1).unsqueeze(0)                          # 1,3,874,1164
            t = F.interpolate(t, size=(NET_H, NET_W), mode="bilinear", align_corners=False)
            arr[i] = t.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
        np.save(cache_f, arr)
    t = torch.from_numpy(arr).to(dtype)
    if device is not None:
        t = t.to(device)
    return t                                                            # (N,384,512,3)


def gt_pairs_net(device=None):
    """GT as pairs (N_PAIRS, 2, 384, 512, 3) float [0,255]."""
    flat = load_gt_net(device=device)
    n = (flat.shape[0] // seq_len) * seq_len
    return flat[:n].view(-1, seq_len, NET_H, NET_W, 3)


# ---------------------------------------------------------------------------
# HNeRV decoder — proven 229K-param arch (PR #95 lineage). Starting point for D2.
# latent (B,latent_dim) -> (B,2,3,384,512) in [0,255].
# ---------------------------------------------------------------------------
class HNeRVDecoder(nn.Module):
    def __init__(self, latent_dim=28, base_channels=36, eval_size=(NET_H, NET_W)):
        super().__init__()
        self.eval_size = eval_size
        self.base_h, self.base_w = 6, 8
        C = base_channels
        self.channels = [C, C, C, int(C * 0.75), int(C * 0.58), int(C * 0.5), int(C * 0.5)]
        self.stem = nn.Linear(latent_dim, self.channels[0] * self.base_h * self.base_w)
        self.blocks = nn.ModuleList()
        self.skips = nn.ModuleList()
        for i in range(6):
            in_ch, out_ch = self.channels[i], self.channels[i + 1]
            self.blocks.append(nn.Conv2d(in_ch, out_ch * 4, 3, padding=1))
            self.skips.append(nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity())
        self.ps = nn.PixelShuffle(2)
        final_ch = self.channels[-1]
        self.refine = nn.Sequential(
            nn.Conv2d(final_ch, final_ch // 2, 3, padding=2, dilation=2),
            nn.Conv2d(final_ch // 2, final_ch, 3, padding=1),
        )
        self.rgb_0 = nn.Conv2d(final_ch, 3, 3, padding=1)
        self.rgb_1 = nn.Conv2d(final_ch, 3, 3, padding=1)

    def forward(self, z):
        B = z.shape[0]
        x = self.stem(z).view(B, self.channels[0], self.base_h, self.base_w)
        x = torch.sin(x)
        for block, skip in zip(self.blocks, self.skips):
            identity = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            identity = skip(identity)
            x = self.ps(block(x))
            x = torch.sin(x + identity)
        x = x + 0.1 * torch.sin(self.refine(x))
        f0 = torch.sigmoid(self.rgb_0(x)) * 255.0
        f1 = torch.sigmoid(self.rgb_1(x)) * 255.0
        return torch.stack([f0, f1], dim=1)                              # (B,2,3,384,512)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# Scorer wrapping the REAL DistortionNet (modules.py). Used for fast dev-eval
# (subset, MPS) during training and exact term computation.
# recon/gt pairs are (B,2,H,W,3) float in [0,255], any H,W (nets resize internally).
# ---------------------------------------------------------------------------
class Scorer:
    def __init__(self, device=None):
        from modules import DistortionNet, segnet_sd_path, posenet_sd_path
        self.device = device or pick_device("mps")
        self.net = DistortionNet().eval().to(self.device)
        self.net.load_state_dicts(posenet_sd_path, segnet_sd_path, self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def distortion(self, gt_pairs, recon_pairs, batch=16):
        """Return (posenet_dist_mean, segnet_dist_mean) over all given pairs."""
        ps, ss, n = 0.0, 0.0, 0
        for i in range(0, gt_pairs.shape[0], batch):
            g = gt_pairs[i:i + batch].to(self.device)
            r = recon_pairs[i:i + batch].to(self.device)
            pd, sd = self.net.compute_distortion(g, r)
            ps += pd.sum().item(); ss += sd.sum().item(); n += g.shape[0]
        return ps / n, ss / n

    @staticmethod
    def score(posenet_dist, segnet_dist, archive_bytes):
        rate = archive_bytes / ORIG_BYTES
        return 100 * segnet_dist + math.sqrt(10 * posenet_dist) + 25 * rate, rate


def chw_pairs_to_hwc(recon):
    """(B,2,3,H,W) [0,255] float -> (B,2,H,W,3) for the scorer."""
    return recon.permute(0, 1, 3, 4, 2).contiguous()


if __name__ == "__main__":
    dev = pick_device("mps")
    print("device:", dev)
    gt = gt_pairs_net()
    print("gt pairs:", tuple(gt.shape))
    dec = HNeRVDecoder()
    print("decoder params:", n_params(dec))
    z = torch.randn(4, 28)
    out = dec(z)
    print("decoder out:", tuple(out.shape))
    sc = Scorer(dev)
    g = gt[:8]
    r = chw_pairs_to_hwc(dec(torch.randn(8, 28)).clamp(0, 255))
    pd, sd = sc.distortion(g, r)
    print(f"random-decoder distortion: posenet={pd:.5f} segnet={sd:.5f}")
