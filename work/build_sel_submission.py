#!/usr/bin/env python
"""Build the no-GPU submission: reused PR101 payload + our per-pair selector.

archive.zip (ZIP_STORED) = payload.bin (PR101 decoder+latents, reused) + choices.bin
(brotli'd per-pair selector indices) + meta.json. Bundles PR101 codec + PR95 model
into src/ so inflate is self-contained.
"""
import json
import shutil
import struct
import zipfile
from pathlib import Path

import brotli
import numpy as np

import sys

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FEC6_SRC = ROOT / "submissions" / "hnerv_fec6_fixed_huffman_k16" / "src"

# args: [choices_npy] [inflate_py] [name]
CHOICES = sys.argv[1] if len(sys.argv) > 1 else "base/selector_choices.npy"
INFLATE = sys.argv[2] if len(sys.argv) > 2 else "runtime_sel/inflate.py"
NAME = sys.argv[3] if len(sys.argv) > 3 else "goal001_selector"


def main():
    # 1) extract PR101 payload from the PR110 archive (strip FP11 wrapper)
    z = zipfile.ZipFile(HERE / "base" / "pr110_archive.zip")
    raw = z.read("x")
    assert raw[:4] == b"FP11"
    src_len = struct.unpack("<I", raw[4:8])[0]
    payload = raw[8:8 + src_len]

    choices = np.load(HERE / CHOICES).astype(np.uint8)
    choices_b = brotli.compress(choices.tobytes(), quality=11)
    meta = {"n_pairs": int(choices.shape[0])}

    out = ROOT / "submissions" / NAME
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    for f in ("payload.bin",):
        pass
    (out / "_payload.bin").write_bytes(payload)
    (out / "_choices.bin").write_bytes(choices_b)
    (out / "_meta.json").write_text(json.dumps(meta))
    with zipfile.ZipFile(out / "archive.zip", "w", compression=zipfile.ZIP_STORED) as z2:
        z2.write(out / "_payload.bin", "payload.bin")
        z2.write(out / "_choices.bin", "choices.bin")
        z2.write(out / "_meta.json", "meta.json")
    for t in ("_payload.bin", "_choices.bin", "_meta.json"):
        (out / t).unlink()

    # bundle reused codec/model + our inflate
    for fn in ("codec.py", "codec_sidecar.py", "model.py"):
        shutil.copy(FEC6_SRC / fn, out / "src" / fn)
    shutil.copy(HERE / INFLATE, out / "inflate.py")
    (out / "inflate.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'python "$HERE/inflate.py" "$1" "$2" "$3"\n')
    (out / "inflate.sh").chmod(0o755)
    (out / "__init__.py").write_text("")

    ab = (out / "archive.zip").stat().st_size
    print(f"[{NAME}] archive={ab:,}B  (payload={len(payload):,} + choices={len(choices_b):,})")
    print(f"  rate={ab/37_545_489:.6f}  25*rate={25*ab/37_545_489:.4f}  vs #1 178,517B/0.1189")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
