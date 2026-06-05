#!/usr/bin/env python
"""Build the stacked no-GPU submission: PR101 payload + frame-0 + frame-1 selectors.

archive.zip (ZIP_STORED) = payload.bin (reused) + choices_f0.bin + choices_f1.bin
(both brotli'd) + meta.json. Bundles PR101 codec + PR95 model + inflate_combined.
"""
import json
import shutil
import struct
import zipfile
from pathlib import Path

import brotli
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FEC6_SRC = ROOT / "submissions" / "hnerv_fec6_fixed_huffman_k16" / "src"
NAME = "goal001_combined"


def main():
    z = zipfile.ZipFile(HERE / "base" / "pr110_archive.zip")
    raw = z.read("x")
    src_len = struct.unpack("<I", raw[4:8])[0]
    payload = raw[8:8 + src_len]

    c0 = np.load(HERE / "base" / "selector_choices_cpu.npy").astype(np.uint8)
    c1 = np.load(HERE / "base" / "selector_choices_seg.npy").astype(np.uint8)
    c0b = brotli.compress(c0.tobytes(), quality=11)
    c1b = brotli.compress(c1.tobytes(), quality=11)
    meta = {"n_pairs": int(c0.shape[0])}

    out = ROOT / "submissions" / NAME
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    (out / "_p.bin").write_bytes(payload)
    (out / "_c0.bin").write_bytes(c0b)
    (out / "_c1.bin").write_bytes(c1b)
    (out / "_m.json").write_text(json.dumps(meta))
    with zipfile.ZipFile(out / "archive.zip", "w", compression=zipfile.ZIP_STORED) as z2:
        z2.write(out / "_p.bin", "payload.bin")
        z2.write(out / "_c0.bin", "choices_f0.bin")
        z2.write(out / "_c1.bin", "choices_f1.bin")
        z2.write(out / "_m.json", "meta.json")
    for t in ("_p.bin", "_c0.bin", "_c1.bin", "_m.json"):
        (out / t).unlink()

    for fn in ("codec.py", "codec_sidecar.py", "model.py"):
        shutil.copy(FEC6_SRC / fn, out / "src" / fn)
    shutil.copy(HERE / "runtime_sel" / "inflate_combined.py", out / "inflate.py")
    (out / "inflate.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'python "$HERE/inflate.py" "$1" "$2" "$3"\n')
    (out / "inflate.sh").chmod(0o755)
    (out / "__init__.py").write_text("")

    ab = (out / "archive.zip").stat().st_size
    print(f"[{NAME}] archive={ab:,}B (payload={len(payload):,} + f0={len(c0b)} + f1={len(c1b)})")
    print(f"  rate={ab/37_545_489:.6f}  25*rate={25*ab/37_545_489:.4f}  vs #1 178,517B/0.1189")


if __name__ == "__main__":
    main()
