"""Pixel-level metrics under lighting shift (sujet 4.4): pixel AUROC and AU-PRO (FPR limit 0.3), vanilla vs B2 variants.

Anomaly map = per-patch nearest-neighbour distance (16x16) bilinearly upsampled to 256x256, Gaussian-smoothed (sigma 4).
Ground-truth masks resized to 256 (nearest). Conditions: clean and severity 3 of the 5 families; seed 0, k=10 target photos, 3 draws.
Outputs results/pixel/rows.csv. (B3 only moves a threshold, so it does not change pixel AUROC / AU-PRO.)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, l2norm  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES  # noqa: E402

OUT = q.REPO / "results" / "pixel"
OUT.mkdir(exist_ok=True)
K, DRAWS, LIM = 10, 3, 0.3


@torch.no_grad()
def maps(raw, bank):
    """raw (N,P,C) -> (N,256,256) numpy anomaly maps."""
    out = []
    for i in range(raw.shape[0]):
        d = (2.0 - 2.0 * l2norm(raw[i]) @ bank.T).min(1).values.reshape(1, 1, 16, 16)
        m = F.interpolate(d, size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        out.append(ndimage.gaussian_filter(m, 4))
    return np.stack(out)


def gt_mask(p):
    cat, defect, name = p.parts[-4], p.parts[-2], p.stem
    mp = q.MVT / cat / "ground_truth" / defect / f"{name}_mask.png"
    return np.asarray(Image.open(mp).convert("L").resize((256, 256), Image.NEAREST)) > 127


def aupro(amaps, masks, lim=LIM, n=60):
    """Area under the per-region-overlap vs FPR curve up to FPR=lim, normalised by lim."""
    normal = amaps[~masks]
    if (masks.sum() == 0) or normal.size == 0:
        return float("nan")
    ths = np.quantile(amaps[masks], np.linspace(0, 1, n))
    ths = np.unique(np.r_[np.quantile(normal, np.linspace(0.5, 1, n)), ths])[::-1]
    regs = []
    for a, m in zip(amaps, masks):
        lab, nl = ndimage.label(m)
        for r in range(1, nl + 1):
            regs.append((a, lab == r))
    fprs, pros = [0.0], [0.0]
    for t in ths:
        fpr = float((normal > t).mean())
        if fpr > lim:
            break
        pros.append(float(np.mean([(a[rm] > t).mean() for a, rm in regs])))
        fprs.append(fpr)
    fprs.append(min(lim, max(fprs[-1], fprs[-1])))
    pros.append(pros[-1])
    order = np.argsort(fprs)
    f, p = np.asarray(fprs)[order], np.asarray(pros)[order]
    return float(np.trapezoid(p, f) / lim) if f[-1] > 0 else 0.0


def main():
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        braw = q.feats(ext, bank_f)
        ref = b2.pool([b2.image_moments(x) for x in braw])
        bank = build_bank(list(braw), 0.25, q.SEED)
        del braw
        paths = good_f + bad_f
        masks = np.stack([np.zeros((256, 256), bool) if p.parent.name == "good" else gt_mask(p) for p in paths])
        for fam, sev in [("clean", 0)] + [(f, 3) for f in SHIFT_FAMILIES]:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            sh = None if fam == "clean" else fam
            tx = q.feats(ext, paths, sh, sev)
            pl = q.feats(ext, pool_f, sh, sev)
            pm = [b2.image_moments(x) for x in pl]
            for v in ("none", "b2a", "b2inst"):
                for d in range(1 if v in ("none", "b2inst") else DRAWS):
                    idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                    tm = b2.pool([pm[i] for i in idx])
                    x = tx if v == "none" else b2.align(tx, "mean" if v == "b2a" else "instance", tm, ref)
                    am = maps(x, bank)
                    rows.append({"cat": cat, "shift": key, "variant": v, "draw": d,
                                 "pixel_auroc": float(roc_auc_score(masks.ravel(), am.ravel())), "aupro": aupro(am, masks)})
            print(cat, key, "done", flush=True)
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
