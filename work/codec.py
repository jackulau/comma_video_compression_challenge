#!/usr/bin/env python
"""D3: quantization + entropy coding of decoder weights + latents.

Target to beat: the current #1 stores 229K decoder params in 162,164 B
(~5.66 bits/param, per-tensor uint8 + fp16 scale + Brotli) and 600x28 latents
in 15,387 B. We use per-tensor symmetric quantization + a range coder
(constriction) with a per-tensor QuantizedGaussian entropy model — which reaches
the gaussian entropy of the quantized weights, and pairs with QAT (train_hnerv
--qat) so the decoder tolerates low bit-widths where entropy is much smaller.

Everything here is byte-exact reversible (range coding is deterministic): the
self-test asserts pack->unpack returns identical quantized codes.
"""
import io
import struct

import numpy as np
import torch

import constriction


# ---- per-tensor symmetric quantization -----------------------------------
def quantize_symmetric(t: torch.Tensor, bits: int):
    qmax = (1 << (bits - 1)) - 1                     # e.g. 7 for 4-bit, 127 for 8-bit
    amax = t.abs().max().item()
    scale = (amax / qmax) if amax > 0 else 1.0
    codes = torch.clamp(torch.round(t / scale), -qmax, qmax).to(torch.int32)
    return codes.cpu().numpy(), float(scale), qmax


def _encode_codes(codes_flat: np.ndarray, qmax: int) -> bytes:
    """Range-encode int symbols in [-qmax,qmax] under a QuantizedGaussian(std=empirical).

    std MUST survive float32 storage bit-identically (the decoder rebuilds the same
    entropy model from the stored float32), else the range coder desyncs.
    """
    std = float(np.float32(codes_flat.std() or 1.0))
    model = constriction.stream.model.QuantizedGaussian(-qmax, qmax)
    enc = constriction.stream.queue.RangeEncoder()
    means = np.zeros(codes_flat.shape[0], dtype=np.float64)
    stds = np.full(codes_flat.shape[0], std, dtype=np.float64)
    enc.encode(codes_flat.astype(np.int32), model, means, stds)
    payload = enc.get_compressed().tobytes()         # uint32 words
    # header: qmax(u16) std(f32) nwords(u32) nsym(u32)
    head = struct.pack("<HfII", qmax, std, len(payload) // 4, codes_flat.shape[0])
    return head + payload


def _decode_codes(buf: io.BytesIO) -> np.ndarray:
    qmax, std, nwords, nsym = struct.unpack("<HfII", buf.read(struct.calcsize("<HfII")))
    payload = buf.read(nwords * 4)
    words = np.frombuffer(payload, dtype=np.uint32)
    model = constriction.stream.model.QuantizedGaussian(-qmax, qmax)
    dec = constriction.stream.queue.RangeDecoder(words)
    means = np.zeros(nsym, dtype=np.float64)
    stds = np.full(nsym, std, dtype=np.float64)
    return dec.decode(model, means, stds).astype(np.int32)


# ---- full archive pack/unpack --------------------------------------------
def pack(decoder_sd: dict, latents: torch.Tensor, bits_w=8, bits_l=8,
         latent_delta=True) -> bytes:
    """Serialize decoder state_dict + latents to entropy-coded bytes."""
    out = io.BytesIO()
    names = list(decoder_sd.keys())
    out.write(struct.pack("<H", len(names)))
    for name in names:
        t = decoder_sd[name]
        codes, scale, qmax = quantize_symmetric(t.float(), bits_w)
        shape = tuple(t.shape)
        nb = name.encode()
        out.write(struct.pack("<Bf B", len(nb), scale, len(shape)))
        out.write(nb)
        out.write(np.asarray(shape, dtype=np.int32).tobytes())
        out.write(_encode_codes(codes.reshape(-1), qmax))

    # latents: (N,D). temporal-delta along N (smooth across time) then quantize.
    lat = latents.detach().float()
    N, D = lat.shape
    lmin = lat.min(0).values
    lscale = ((lat.max(0).values - lmin).clamp_min(1e-6)) / ((1 << bits_l) - 1)
    q = torch.round((lat - lmin) / lscale).to(torch.int32)        # [0, 2^b-1]
    if latent_delta:
        dq = q.clone()
        dq[1:] = q[1:] - q[:-1]
        codes = dq.cpu().numpy().reshape(-1)
        qmax = int(np.abs(codes).max()) + 1
    else:
        codes = q.cpu().numpy().reshape(-1)
        qmax = (1 << bits_l) - 1
    out.write(struct.pack("<IIB?", N, D, bits_l, latent_delta))
    out.write(lmin.cpu().numpy().astype(np.float32).tobytes())
    out.write(lscale.cpu().numpy().astype(np.float32).tobytes())
    out.write(_encode_codes(codes.astype(np.int32), qmax))
    return out.getvalue()


def unpack(data: bytes):
    buf = io.BytesIO(data)
    (n_names,) = struct.unpack("<H", buf.read(2))
    sd = {}
    for _ in range(n_names):
        ln, scale, nd = struct.unpack("<BfB", buf.read(struct.calcsize("<BfB")))
        name = buf.read(ln).decode()
        shape = tuple(np.frombuffer(buf.read(nd * 4), dtype=np.int32).tolist())
        codes = _decode_codes(buf)
        sd[name] = torch.from_numpy(codes.reshape(shape).astype(np.float32) * scale)
    N, D, bits_l, latent_delta = struct.unpack("<IIB?", buf.read(struct.calcsize("<IIB?")))
    lmin = torch.from_numpy(np.frombuffer(buf.read(D * 4), dtype=np.float32).copy())
    lscale = torch.from_numpy(np.frombuffer(buf.read(D * 4), dtype=np.float32).copy())
    codes = _decode_codes(buf).reshape(N, D)
    q = codes.copy()
    if latent_delta:
        q = np.cumsum(q, axis=0)
    lat = torch.from_numpy(q.astype(np.float32)) * lscale.unsqueeze(0) + lmin.unsqueeze(0)
    return sd, lat


def _selftest():
    torch.manual_seed(0)
    from common import HNeRVDecoder
    dec = HNeRVDecoder()
    sd = dec.state_dict()
    latents = torch.randn(600, 28) * 0.3
    for bits in (8, 6, 4):
        blob = pack(sd, latents, bits_w=bits, bits_l=8)
        sd2, lat2 = unpack(blob)
        # byte-exact reversibility of the QUANTIZED representation
        for k in sd:
            c1, s1, qm = quantize_symmetric(sd[k].float(), bits)
            ref = torch.from_numpy(c1.astype(np.float32) * s1)
            assert torch.equal(ref, sd2[k]), f"mismatch {k} @ {bits}b"
        nparam = sum(v.numel() for v in sd.values())
        print(f"bits={bits}: archive={len(blob):,}B  decoder_only~"
              f"{len(blob)-len(pack({}, latents,bits_l=8)):,}B  bits/param={8*len(blob)/nparam:.2f}  roundtrip OK")


if __name__ == "__main__":
    _selftest()
