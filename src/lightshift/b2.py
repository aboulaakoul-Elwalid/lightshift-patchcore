"""B2 — feature-statistic alignment (AdaBN-style), deployable form.

All statistics are per-channel over patches. The *reference* moments come from the
images the memory bank was built from (reference lighting). The *target* moments come
from k normal images captured under the new lighting. No clean counterpart of the
target images is ever needed (the pilot's paired "oracle" estimate did need it).

Modes
  none     identity (vanilla)
  mean     f - (mu_t - mu_r)                      (B2a, AdaBN-style, mean only)
  meanstd  (f - mu_t) / sd_t * sd_r + mu_r        (B2b, AdaBN-style, corrected: ratio of stds)
  instance per image: (f - mu_img) / sd_img * sd_r + mu_r      (sujet variant (b): no target data at all)
  coral    (f - mu_t) Ct^(-1/2) Cr^(1/2) + mu_r                (sujet variant (c): covariance alignment, shrunk)

Note: the pilot's B2b multiplied by the *target std* instead of sd_r / sd_t, which
is not an AdaBN-style rescale; that is why it looked uniformly harmful there.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

EPS = 1e-6


@dataclass
class Moments:
    mean: torch.Tensor  # (C,)
    var: torch.Tensor  # (C,)
    cov: torch.Tensor | None = None  # (C, C), only for CORAL


def image_moments(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(P, C) -> per-channel mean and mean-of-squares for one image."""
    return raw.mean(0), (raw**2).mean(0)


def pool(per_image: list[tuple[torch.Tensor, torch.Tensor]]) -> Moments:
    """Pool per-image (mean, mean-of-squares) -> dataset moments (equal patch count per image)."""
    m = torch.stack([a for a, _ in per_image]).mean(0)
    s = torch.stack([b for _, b in per_image]).mean(0)
    return Moments(m, torch.clamp(s - m**2, min=0.0))


def cov_moments(raws: list[torch.Tensor], shrink: float = 0.1) -> Moments:
    """Pooled mean / variance / shrunk covariance over the patches of several images ((P, C) each)."""
    x = torch.cat(raws).double()
    mu = x.mean(0)
    xc = x - mu
    cov = xc.T @ xc / (len(x) - 1)
    c = cov.shape[0]
    cov = (1 - shrink) * cov + shrink * torch.trace(cov) / c * torch.eye(c, dtype=cov.dtype, device=cov.device)
    return Moments(mu.float(), torch.diagonal(cov).float().clone(), cov)


def _sym_pow(m: torch.Tensor, p: float) -> torch.Tensor:
    w, v = torch.linalg.eigh(m)
    return (v * w.clamp_min(1e-8) ** p) @ v.T


def coral_matrix(target: Moments, ref: Moments) -> torch.Tensor:
    """T = Ct^(-1/2) Cr^(1/2): maps target-whitened features onto the reference covariance."""
    if target.cov is None or ref.cov is None:
        raise ValueError("coral needs covariance moments (use cov_moments)")
    return (_sym_pow(target.cov, -0.5) @ _sym_pow(ref.cov, 0.5)).float()


def align(raw: torch.Tensor, mode: str, target: Moments | None = None, ref: Moments | None = None) -> torch.Tensor:
    """raw: (..., C) unnormalised features -> aligned features (still unnormalised)."""
    if mode == "none":
        return raw
    if mode == "instance":
        pass
    elif target is None or ref is None:
        raise ValueError(f"mode {mode!r} needs target and ref moments")
    if mode == "mean":
        return raw - (target.mean - ref.mean)
    if mode == "meanstd":
        sd_t = torch.sqrt(target.var + EPS)
        sd_r = torch.sqrt(ref.var + EPS)
        return (raw - target.mean) / sd_t * sd_r + ref.mean
    if mode == "instance":
        if ref is None:
            raise ValueError("instance mode needs ref moments")
        m = raw.mean(-2, keepdim=True)
        sd = raw.var(-2, unbiased=False, keepdim=True).add(EPS).sqrt()
        return (raw - m) / sd * torch.sqrt(ref.var + EPS) + ref.mean
    if mode == "coral":
        return (raw - target.mean) @ coral_matrix(target, ref) + ref.mean
    raise ValueError(f"unknown B2 mode {mode!r}")
