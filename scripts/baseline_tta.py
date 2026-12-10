"""Literature comparison (sujet 4.3): a simplified test-time adaptation baseline inspired by RoDA
(Liao et al., arXiv 2503.14910: test-time adaptation of BatchNorm affine parameters with an optimal-transport loss to the PatchCore memory bank).

NOT a reproduction: RoDA adapts the BatchNorm affine parameters inside the backbone with a Sinkhorn/OT loss on 20% of the shifted test set;
the paper leaves the loss weights, optimiser and iteration counts unspecified. Our stand-in adapts a per-channel affine map (scale a, shift b) of the
FROZEN patch features by minimising the mean nearest-neighbour distance of the k unlabeled target photos to the bank (+ ridge to identity),
100 Adam steps, lr 0.02. Same protocol as qr4_ncurve (seed 0, k=10, 3 draws, severity 3 of 5 families + clean). Outputs results/tta/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores, l2norm  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES  # noqa: E402

OUT = q.REPO / "results" / "tta"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA, STEPS, LR, RIDGE = 10, 3, 0.1, 100, 0.02, 1.0


def fit_affine(x, bank, ref_mean, ref_sd):
    """x (k,P,C) raw target features. Returns (scale, shift) in the standardised feature space."""
    z = (x - ref_mean) / ref_sd
    a = torch.ones(x.shape[-1], device=x.device, requires_grad=True)
    b = torch.zeros(x.shape[-1], device=x.device, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=LR)
    flat = z.reshape(-1, z.shape[-1])
    sub = flat[torch.randperm(len(flat), device=x.device)[:1024]]
    for _ in range(STEPS):
        opt.zero_grad()
        y = l2norm((sub * a + b) * ref_sd + ref_mean)
        loss = (2 - 2 * (y @ bank.T).max(1).values).mean() + RIDGE * (((a - 1) ** 2).mean() + (b**2).mean())
        loss.backward()
        opt.step()
    return a.detach(), b.detach()


def main():
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        braw = q.feats(ext, bank_f)
        ref = b2.pool([b2.image_moments(x) for x in braw])
        ref_sd = torch.sqrt(ref.var + 1e-6)
        bank = build_bank(list(braw), 0.25, q.SEED)
        del braw
        thr_src = conformal_threshold(image_scores(q.feats(ext, cal_f), bank), ALPHA)
        for fam, sev in [("clean", 0)] + [(f, 3) for f in SHIFT_FAMILIES]:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            sh = None if fam == "clean" else fam
            tg, tb, pl = (q.feats(ext, p, sh, sev) for p in (good_f, bad_f, pool_f))
            pm = [b2.image_moments(x) for x in pl]
            y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                tm = b2.pool([pm[i] for i in idx])
                a, b = fit_affine(pl[idx], bank, ref.mean, ref_sd)
                fns = {"none": lambda x: x, "b2a": lambda x: b2.align(x, "mean", tm, ref),
                       "tta": lambda x: ((x - ref.mean) / ref_sd * a + b) * ref_sd + ref.mean}
                for v, fn in fns.items():
                    sg, sb, sp = (image_scores(fn(x), bank) for x in (tg, tb, pl[idx]))
                    thr = conformal_threshold(sp, ALPHA)
                    rows.append({"cat": cat, "shift": key, "variant": v, "draw": d, "auroc": roc_auc_score(y, np.r_[sg, sb]),
                                 "fpr_src": float(np.mean(sg > thr_src)), "tpr_src": float(np.mean(sb > thr_src)),
                                 "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))})
            print(cat, key, "done", flush=True)
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
