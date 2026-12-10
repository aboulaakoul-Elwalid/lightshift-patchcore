"""QR6 (sujet): limits. Do B2/B3 survive NON-photometric shifts (blur, perspective, rotation)?

Same protocol as qr4_ncurve (split seed 0, k=10 target photos under the same corruption, 5 draws, alpha 0.1), severities 2-4.
Variants: none (vanilla; B3-only with the target threshold), b2a, b2inst, coral. Outputs results/limits/rows.csv
Prediction registered in the sujet: they fail (B3 may keep FPR but detection collapses; B2 cannot undo geometry/blur).
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.corrupt import KINDS, corrupt  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402

OUT = q.REPO / "results" / "limits"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA = 10, 5, 0.1


def feats(ext, paths, kind, sev):
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if kind:
            img = corrupt(img, kind, sev, seed=q.SEED)
        out.append(ext.raw(img))
    return torch.stack(out)


def main():
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        braw = feats(ext, bank_f, None, 0)
        ref = b2.pool([b2.image_moments(x) for x in braw])
        ref_cov = b2.cov_moments(list(braw), shrink=0.1)
        cr_half = b2._sym_pow(ref_cov.cov, 0.5).float()
        bank = build_bank(list(braw), 0.25, q.SEED)
        del braw
        thr_src = conformal_threshold(image_scores(feats(ext, cal_f, None, 0), bank), ALPHA)
        y = None
        for kind, sev in [(None, 0)] + [(k, s) for k in KINDS for s in (2, 3, 4)]:
            key = "clean" if kind is None else f"{kind}-s{sev}"
            tg, tb, pl = (feats(ext, p, kind, sev) for p in (good_f, bad_f, pool_f))
            pm = [b2.image_moments(x) for x in pl]
            y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                tm = b2.pool([pm[i] for i in idx])
                ct = b2.cov_moments([pl[i] for i in idx], shrink=0.1)
                T = b2._sym_pow(ct.cov, -0.5).float() @ cr_half
                fns = {"none": lambda x: x, "b2a": lambda x: b2.align(x, "mean", tm, ref),
                       "b2inst": lambda x: b2.align(x, "instance", None, ref), "coral": lambda x: (x - ct.mean) @ T + ref.mean}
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
