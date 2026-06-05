#!/usr/bin/env python
"""Assemble a self-contained submission dir from a trained checkpoint.

  submissions/<name>/
    archive.zip        (ZIP_STORED of payload.bin + meta.json)   <- counts toward rate
    inflate.sh         (DATA_DIR OUTPUT_DIR FILE_LIST -> <base>.raw)
    inflate.py         (runtime decoder)
    src/{codec.py, decoder_rt.py}

Reports archive bytes + implied rate + 25*rate term. Quantize/entropy-code via codec.py.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch

from common import HERE, ORIG_BYTES
import codec

RUNTIME = HERE / "runtime"
ROOT = HERE.parent

INFLATE_SH = """#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$HERE/inflate.py" "$1" "$2" "$3"
"""


def build(ckpt_path, name, bits_w=8, bits_l=8):
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["decoder"]
    latents = ck["latents"]
    latent_dim = ck.get("latent_dim", 28)
    base_channels = ck.get("base_channels", 36)

    blob = codec.pack(sd, latents, bits_w=bits_w, bits_l=bits_l)
    meta = {"latent_dim": latent_dim, "base_channels": base_channels,
            "eval_size": [384, 512], "n_pairs": int(latents.shape[0]),
            "bits_w": bits_w, "bits_l": bits_l}

    out = ROOT / "submissions" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    (out / "payload.bin").write_bytes(blob)            # staged, then zipped
    (out / "meta.json").write_text(json.dumps(meta))
    with zipfile.ZipFile(out / "archive.zip", "w", compression=zipfile.ZIP_STORED) as z:
        z.write(out / "payload.bin", "payload.bin")
        z.write(out / "meta.json", "meta.json")
    (out / "payload.bin").unlink()
    (out / "meta.json").unlink()

    shutil.copy(RUNTIME / "inflate.py", out / "inflate.py")
    shutil.copy(RUNTIME / "decoder_rt.py", out / "src" / "decoder_rt.py")
    shutil.copy(HERE / "codec.py", out / "src" / "codec.py")
    (out / "inflate.sh").write_text(INFLATE_SH)
    (out / "inflate.sh").chmod(0o755)
    (out / "__init__.py").write_text("")

    abytes = (out / "archive.zip").stat().st_size
    rate = abytes / ORIG_BYTES
    print(f"[{name}] archive={abytes:,}B  blob={len(blob):,}B  rate={rate:.6f}  25*rate={25*rate:.4f}")
    print(f"  vs #1 archive 178,517B (25*rate=0.1189). dir: {out}")
    return out, abytes, rate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bits-w", type=int, default=8)
    ap.add_argument("--bits-l", type=int, default=8)
    args = ap.parse_args()
    build(args.ckpt, args.name, args.bits_w, args.bits_l)
