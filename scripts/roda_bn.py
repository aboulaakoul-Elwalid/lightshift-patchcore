"""Closer RoDA-style baseline (Liao et al., arXiv 2503.14910): test-time adaptation of the BatchNorm AFFINE parameters INSIDE the backbone by minimising
a Sinkhorn (entropic optimal-transport) distance between the target patch features and the PatchCore memory bank, using the k unlabeled target photos.

Differences from the paper (kept explicit in the report): the paper adapts on 20% of the shifted test set (k=10 photos here), uses unspecified
hyper-parameters (ours, fixed a priori and never tuned on test data: Adam lr 5e-4, 30 steps, Sinkhorn eps 0.05, 30 iterations, 512 target patches vs 1024
bank vectors), and our PatchCore omits the 3x3 aggregation. BN running statistics are kept (eval mode), only weight/bias are trained; weights are restored
after each draw. Protocol as qr4/tta: seed 0, k=10, 3 draws, clean + severity 3 of 5 families. Outputs results/roda/rows.csv
"""
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores, l2norm  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES, shifted_pil  # noqa: E402
from PIL import Image  # noqa: E402

OUT = q.REPO / "results" / "roda"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA, STEPS, LR, EPS, ITERS, NT, NB = 10, 3, 0.1, 30, 5e-4, 0.05, 30, 512, 1024


def sinkhorn(cost, eps=EPS, iters=ITERS):
    n, m = cost.shape
    log_a, log_b = -np.log(n), -np.log(m)
    f = torch.zeros(n, device=cost.device)
    g = torch.zeros(m, device=cost.device)
    for _ in range(iters):
        f = eps * (log_a - torch.logsumexp((g[None, :] - cost) / eps, dim=1))
        g = eps * (log_b - torch.logsumexp((f[:, None] - cost) / eps, dim=0))
    plan = torch.exp((f[:, None] + g[None, :] - cost) / eps)
    return (plan * cost).sum()


def raw_grad(ext, x):
    f2, f3 = ext.model(x)
    f2 = F.interpolate(f2, scale_factor=0.5, mode="bilinear")
    return torch.cat([f2.flatten(2), f3.flatten(2)], dim=1).permute(0, 2, 1)  # (B,P,C)


def adapt(ext, imgs, bank):
    bn = [m for m in ext.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    params = [p for m in bn for p in (m.weight, m.bias)]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=LR)
    x = torch.stack([ext.tr(i) for i in imgs]).to(ext.device)
    for _ in range(STEPS):
        opt.zero_grad()
        f = raw_grad(ext, x).reshape(-1, bank.shape[1])
        f = l2norm(f[torch.randperm(len(f), device=f.device)[:NT]])
        b = bank[torch.randperm(len(bank), device=bank.device)[:NB]]
        loss = sinkhorn(2 - 2 * f @ b.T)
        loss.backward()
        opt.step()
    for p in params:
        p.requires_grad_(False)


def feats_pil(ext, imgs):
    return torch.stack([ext.raw(i) for i in imgs])


def main():
    ext, rows = Extractor(), []
    for p in ext.model.parameters():
        p.requires_grad_(False)
    orig = copy.deepcopy(ext.model.state_dict())
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        ext.model.load_state_dict(orig)
        bank = build_bank(list(q.feats(ext, bank_f)), 0.25, q.SEED)
        thr_src = conformal_threshold(image_scores(q.feats(ext, cal_f), bank), ALPHA)
        for fam, sev in [("clean", 0)] + [(f, 3) for f in SHIFT_FAMILIES]:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            ld = lambda ps: [shifted_pil(Image.open(p).convert("RGB"), fam, sev, rng_seed=q.SEED) if fam != "clean" else Image.open(p).convert("RGB") for p in ps]  # noqa: E731
            ig, ib, ip = ld(good_f), ld(bad_f), ld(pool_f)
            y = np.r_[np.zeros(len(ig)), np.ones(len(ib))]
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                ext.model.load_state_dict(orig)
                adapt(ext, [ip[i] for i in idx], bank)
                with torch.no_grad():
                    sg, sb, sp = (image_scores(feats_pil(ext, im), bank) for im in (ig, ib, [ip[i] for i in idx]))
                thr = conformal_threshold(sp, ALPHA)
                rows.append({"cat": cat, "shift": key, "variant": "roda_bn", "draw": d, "auroc": roc_auc_score(y, np.r_[sg, sb]),
                             "fpr_src": float(np.mean(sg > thr_src)), "tpr_src": float(np.mean(sb > thr_src)),
                             "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))})
            print(cat, key, "done", flush=True)
    ext.model.load_state_dict(orig)
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
