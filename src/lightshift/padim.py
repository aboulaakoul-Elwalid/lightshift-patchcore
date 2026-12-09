"""B4 second scorer: PaDiM-style per-position Gaussian on the same backbone features.

Not a different backbone (we reuse the WRN-50 layer2+3 patch features, 256 positions x 1536 channels) but a
different decision model: parametric (mean and covariance per position, Mahalanobis distance) instead of
non-parametric nearest neighbour. Used to test whether the lighting-shift threshold collapse and the B2/B3
repairs are specific to the PatchCore memory bank.
"""
from __future__ import annotations

import torch


class PaDiM:
    def __init__(self, d: int = 200, eps: float = 0.01, seed: int = 0):
        self.d, self.eps, self.seed = d, eps, seed

    def fit(self, raw: torch.Tensor) -> "PaDiM":
        """raw: (N, P, C) unnormalised features of the bank images."""
        g = torch.Generator().manual_seed(self.seed)
        self.idx = torch.randperm(raw.shape[2], generator=g)[: self.d]
        self.idx = self.idx.to(raw.device)
        x = raw[:, :, self.idx].double()  # (N, P, d)
        n = x.shape[0]
        self.mu = x.mean(0)  # (P, d)
        xc = x - self.mu
        cov = torch.einsum("npd,npe->pde", xc, xc) / (n - 1) + self.eps * torch.eye(self.d, dtype=torch.double, device=x.device)
        self.prec = torch.linalg.inv(cov)  # (P, d, d)
        return self

    @torch.no_grad()
    def scores(self, raw: torch.Tensor) -> "torch.Tensor":
        """(N, P, C) -> (N,) image score = max over positions of the Mahalanobis distance."""
        x = raw[:, :, self.idx].double() - self.mu
        m = torch.einsum("npd,pde,npe->np", x, self.prec, x).clamp_min(0).sqrt()
        return m.max(1).values.float().cpu()
