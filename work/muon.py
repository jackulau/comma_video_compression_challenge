#!/usr/bin/env python
"""Muon optimizer (Keller Jordan) — orthogonalized-momentum for 2D+ weights.

PR #95 (`hnerv_muon`) used Muon to converge the HNeRV decoder far faster than Adam,
which plateaus on these conv stacks. Muon does SGD-momentum then orthogonalizes the
update via a quintic Newton-Schulz iteration (no SVD), which empirically gives much
better per-step progress for matrix-shaped params. 1D params (biases/norms) and the
latents should still use Adam — Muon is only for 2D+ weight matrices.
"""
import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalize a 2D matrix via a quintic Newton-Schulz iteration (bf16 inner loop)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(g)
                buf = st["m"]
                buf.mul_(grp["momentum"]).add_(g)
                u = g.add(buf, alpha=grp["momentum"]) if grp["nesterov"] else buf
                shp = u.shape
                mat = u.reshape(shp[0], -1) if u.ndim > 2 else u
                if mat.ndim == 2 and min(mat.shape) > 1:
                    mat = zeropower_via_newtonschulz5(mat, grp["ns_steps"])
                    # scale so update RMS ~ matches the matrix aspect (Keller Jordan)
                    scale = max(1.0, mat.size(0) / mat.size(1)) ** 0.5
                    u = (mat * scale).reshape(shp)
                p.add_(u, alpha=-grp["lr"])


def build_muon_adam(decoder, latents, muon_lr=0.02, adam_lr=1.5e-3):
    """Muon for the decoder's 2D+ weights; Adam for 1D params (bias/norm) + latents."""
    w2d = [p for p in decoder.parameters() if p.ndim >= 2]
    w1d = [p for p in decoder.parameters() if p.ndim < 2]
    muon = Muon(w2d, lr=muon_lr, momentum=0.95)
    adam = torch.optim.Adam([{"params": w1d, "lr": adam_lr},
                             {"params": [latents], "lr": adam_lr * 4}])
    return muon, adam


if __name__ == "__main__":
    # smoke: orthogonalization shapes + a few steps on a toy conv weight
    import sys
    sys.path.insert(0, ".")
    torch.manual_seed(0)
    w = torch.randn(36, 144, 3, 3, requires_grad=True)   # conv-like 4D
    lat = torch.randn(600, 28, requires_grad=True)
    from types import SimpleNamespace
    dec = SimpleNamespace(parameters=lambda: [w])
    muon, adam = build_muon_adam(dec, lat)
    for _ in range(3):
        loss = (w ** 2).sum() + (lat ** 2).sum()
        muon.zero_grad(); adam.zero_grad()
        loss.backward()
        muon.step(); adam.step()
    print("muon smoke OK; w norm", float(w.norm()), "lat norm", float(lat.norm()))
