#!/usr/bin/env python
"""Scorer-aware ffmpeg AV1 sweep for the best LOCAL (no-train) submission.

Best classical leaderboard recipe = scale 0.45 lanczos + libsvtav1 preset0 crf33
+ film-grain22 keyint180 (roi_v2 = 1.944). The classical cluster is tightly packed
(1.9-2.1, distortion wall). Our edge: rank variants by the REAL segnet+posenet score
(most submitters tuned PSNR/visual), and try encoding at the exact net resolution
(512x384) since both nets downsample there anyway.

For each variant: encode 0.mkv -> measured archive bytes -> decode -> score (real nets,
subset, MPS) -> full contest score. Ranks; the winner is validated by real evaluate.sh.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import NET_H, NET_W, ORIG_BYTES, Scorer, gt_pairs_net, pick_device

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "videos" / "0.mkv"
FFMPEG = "ffmpeg"


def encode(scale_expr, crf, grain, preset=4, keyint=180, extra_vf=""):
    """Encode 0.mkv -> temp .mkv, return (path, bytes)."""
    out = Path(tempfile.mktemp(suffix=".mkv"))
    vf = f"scale={scale_expr}:flags=lanczos"
    if extra_vf:
        vf = extra_vf + "," + vf
    params = f"film-grain={grain}:keyint={keyint}:scd=0"
    cmd = [FFMPEG, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-i", str(VIDEO), "-vf", vf, "-pix_fmt", "yuv420p",
           "-c:v", "libsvtav1", "-preset", str(preset), "-crf", str(crf),
           "-svtav1-params", params, str(out)]
    subprocess.run(cmd, check=True)
    return out, out.stat().st_size


def decode_pairs(path, n_pairs, device):
    """Decode encoded video -> (n_pairs,2,H,W,3) float, same path as the eval (yuv420_to_rgb)."""
    import av
    import sys
    sys.path.insert(0, str(ROOT))
    from frame_utils import yuv420_to_rgb
    container = av.open(str(path))
    frames = []
    for fr in container.decode(container.streams.video[0]):
        frames.append(yuv420_to_rgb(fr))           # (h,w,3) uint8 at encoded res
        if len(frames) >= n_pairs * 2:
            break
    container.close()
    t = torch.stack([torch.as_tensor(np.asarray(f)) for f in frames]).float()  # (N,h,w,3)
    # upscale to camera res then the scorer downsamples to net res (matches inflate path)
    t = t.permute(0, 3, 1, 2)
    t = F.interpolate(t, size=(NET_H, NET_W), mode="bicubic", align_corners=False).clamp(0, 255)
    t = t.permute(0, 2, 3, 1)                       # (N,384,512,3)
    n = (t.shape[0] // 2) * 2
    return t[:n].view(-1, 2, NET_H, NET_W, 3).to(device)


def main():
    dev = pick_device("mps")
    scorer = Scorer(dev)
    SUB = 120
    gt = gt_pairs_net(device=dev)[:SUB]

    # net-exact 512x384, and the proven 0.45 (~524x393)
    SCALES = {"net512x384": "512:384", "s045": "trunc(iw*0.45/2)*2:trunc(ih*0.45/2)*2",
              "s050": "trunc(iw*0.50/2)*2:trunc(ih*0.50/2)*2"}
    grid = []
    for sname, sexpr in SCALES.items():
        for crf in (28, 31, 34, 38):
            for grain in (0, 22):
                grid.append((sname, sexpr, crf, grain, ""))
    # a couple unsharp variants on the best scale (sharpen helps segnet boundaries)
    for crf in (31, 34):
        grid.append(("net512x384", "512:384", crf, 0, "unsharp=5:5:0.8:5:5:0.0"))

    results = []
    for sname, sexpr, crf, grain, vf in grid:
        try:
            path, nbytes = encode(sexpr, crf, grain, extra_vf=vf)
            recon = decode_pairs(path, SUB, dev)
            path.unlink(missing_ok=True)
            m = min(recon.shape[0], gt.shape[0])
            pd, sd = scorer.distortion(gt[:m], recon[:m])
            score, rate = Scorer.score(pd, sd, nbytes)
            tag = f"{sname} crf{crf} grain{grain}{' unsharp' if vf else ''}"
            results.append((score, tag, nbytes, pd, sd, rate))
            print(f"{score:6.3f}  {tag:34s} bytes={nbytes:>7} seg={sd:.4f} pose={pd:.4f} 25r={25*rate:.3f}", flush=True)
        except Exception as e:
            print(f"FAIL {sname} crf{crf} grain{grain}: {str(e)[:60]}", flush=True)

    results.sort()
    print("\n=== TOP 5 (subset score, lower=better) ===")
    for score, tag, nbytes, pd, sd, rate in results[:5]:
        print(f"{score:6.3f}  {tag:34s} bytes={nbytes} seg={sd:.4f} pose={pd:.4f}")


if __name__ == "__main__":
    main()
