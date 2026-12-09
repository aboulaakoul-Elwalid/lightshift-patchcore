"""B4: are the failure and the repairs PatchCore-specific? Same protocol as qr4_ncurve (k=10), PaDiM-style scorer.
Variants: none (vanilla, source threshold and recalibrated B3), b2a (+ B3). Outputs results/b4/rows.csv"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.padim import PaDiM  # noqa: E402
from lightshift.patchcore import Extractor  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES  # noqa: E402

OUT = q.REPO / "results" / "b4"
OUT.mkdir(parents=True, exist_ok=True)
K, DRAWS = 10, 10


def main():
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        braw = q.feats(ext, bank_f)
        ref = b2.pool([b2.image_moments(x) for x in braw])
        model = PaDiM().fit(braw)
        del braw
        thr_src = conformal_threshold(model.scores(q.feats(ext, cal_f)).numpy(), q.ALPHA)
        for fam, sev in [("clean", 0)] + [(f, s) for f in SHIFT_FAMILIES for s in q.SEVS]:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            sh = None if fam == "clean" else fam
            tg, tb, pl = (q.feats(ext, p, sh, sev) for p in (good_f, bad_f, pool_f))
            pm = [b2.image_moments(x) for x in pl]
            y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                tm = b2.pool([pm[i] for i in idx])
                for variant in ("none", "b2a"):
                    a = (lambda x: x) if variant == "none" else (lambda x: b2.align(x, "mean", tm, ref))
                    sg, sb, sp = (model.scores(a(x)).numpy() for x in (tg, tb, pl[idx]))
                    thr = conformal_threshold(sp, q.ALPHA)
                    rows.append({"cat": cat, "shift": key, "variant": variant, "draw": d,
                                 "auroc": roc_auc_score(y, np.r_[sg, sb]),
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
