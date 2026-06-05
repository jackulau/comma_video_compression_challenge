#!/usr/bin/env python
"""Lossless per-tensor weight re-coder to beat their 162KB Brotli decoder blob.

Clean + provably lossless: per tensor, the distinct float values form a codebook;
each weight -> its index. Range-code the indices under the per-tensor empirical
distribution (constriction), which hits the index entropy. Store the codebook
(fp16) + coded indices. dequant = codebook[indices] reproduces the EXACT weights,
so the reconstruction (and 0.1921 distortion) is byte-identical; only rate drops.

Big tensors: index entropy << 8 bits, codebook overhead amortized -> net win.
"""
import io
import struct

import numpy as np
import torch
import constriction


def encode_tensor(w: np.ndarray) -> bytes:
    flat = w.astype(np.float32).ravel()
    vals, inv = np.unique(flat, return_inverse=True)        # vals sorted; inv = indices
    K = len(vals)
    inv = inv.astype(np.int32)
    out = io.BytesIO()
    out.write(struct.pack("<II", K, inv.shape[0]))
    out.write(vals.astype(np.float16).tobytes())            # codebook
    if K <= 1:
        return out.getvalue()                               # constant tensor: indices all 0, implicit
    # empirical frequencies -> static Categorical; store counts (u32) so decoder rebuilds identical model
    counts = np.bincount(inv, minlength=K).astype(np.uint32)
    out.write(counts.tobytes())
    probs = (counts / counts.sum()).astype(np.float64)
    model = constriction.stream.model.Categorical(probs, perfect=False)
    enc = constriction.stream.queue.RangeEncoder()
    enc.encode(inv, model)
    payload = enc.get_compressed().tobytes()
    out.write(struct.pack("<I", len(payload)))
    out.write(payload)
    return out.getvalue()


def decode_tensor(buf: io.BytesIO, shape):
    K, n = struct.unpack("<II", buf.read(8))
    vals = np.frombuffer(buf.read(K * 2), dtype=np.float16).astype(np.float32)
    if K <= 1:
        idx = np.zeros(n, dtype=np.int32)
    else:
        counts = np.frombuffer(buf.read(K * 4), dtype=np.uint32)
        probs = (counts / counts.sum()).astype(np.float64)
        model = constriction.stream.model.Categorical(probs, perfect=False)
        (plen,) = struct.unpack("<I", buf.read(4))
        words = np.frombuffer(buf.read(plen), dtype=np.uint32)
        dec = constriction.stream.queue.RangeDecoder(words)
        idx = dec.decode(model, n)
    return torch.from_numpy(vals[idx].reshape(shape).astype(np.float32))


def pack_decoder(sd: dict) -> bytes:
    out = io.BytesIO()
    names = list(sd.keys())
    out.write(struct.pack("<H", len(names)))
    for name in names:
        nb = name.encode(); t = sd[name]
        shp = tuple(t.shape)
        out.write(struct.pack("<BB", len(nb), len(shp)))
        out.write(nb)
        out.write(np.asarray(shp, dtype=np.int32).tobytes())
        out.write(encode_tensor(t.float().numpy()))
    return out.getvalue()


def unpack_decoder(data: bytes) -> dict:
    buf = io.BytesIO(data)
    (n,) = struct.unpack("<H", buf.read(2))
    sd = {}
    for _ in range(n):
        ln, nd = struct.unpack("<BB", buf.read(2))
        name = buf.read(ln).decode()
        shp = tuple(np.frombuffer(buf.read(nd * 4), dtype=np.int32).tolist())
        sd[name] = decode_tensor(buf, shp)
    return sd


if __name__ == "__main__":
    ck = torch.load("work/base/pr_base.pt", map_location="cpu")
    sd = ck["decoder"]
    blob = pack_decoder(sd)
    sd2 = unpack_decoder(blob)
    lossless = all(torch.equal(sd[k].float(), sd2[k]) for k in sd)
    nparam = sum(v.numel() for v in sd.values())
    print(f"lossless: {lossless}")
    print(f"my decoder blob: {len(blob):,} bytes ({8*len(blob)/nparam:.3f} bits/param)")
    print(f"their decoder blob: 162,164 bytes (5.66 bits/param)")
    print(f"=> {'WIN ' + str(162164-len(blob)) + 'B saved' if len(blob) < 162164 else 'LOSE by ' + str(len(blob)-162164) + 'B'}")
