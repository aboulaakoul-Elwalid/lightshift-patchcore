"""Negative control (registered under QR4): does B2 erase real defects, in particular colour defects?

Per defect type (MVTec test sub-folders, e.g. leather/color, bottle/contamination, hazelnut/print) we compare
image AUROC (good vs that defect type) and TPR at the recalibrated B3 threshold for vanilla / B2a / B2b, under
colour_temp-3, brightness-3, shading-3 and no shift, with k normal target photos (k=10 and 25, 10 draws each).
Same split / bank / extractor as scripts/qr4_ncurve.py.
Falsified (B2 erases defects) if some defect type loses >= 5 AUROC points under B2a at k=10 on average over shifts.
Outputs results/negctl/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402

OUT = q.REPO / "results" / "negctl"
OUT.mkdir(parents=True, exist_ok=True)
CONDS = [("clean", 0), ("colour_temp", 3), ("brightness", 3), ("shading", 3)]
KS, DRAWS = (10, 25), 10


def main():
    rows = []
    ext = Extractor()
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        types = sorted({p.parent.name for p in bad_f})
        bank_raw = q.feats(ext, bank_f)
        ref = b2.pool([b2.image_moments(x) for x in bank_raw])
        bank = build_bank(list(bank_raw), 0.25, q.SEED)
        del bank_raw
        for fam, sev in CONDS:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            fam_arg = "color_temp" if fam == "colour_temp" else fam
            sh = None if fam == "clean" else fam_arg
            tg, tb = q.feats(ext, good_f, sh, sev), q.feats(ext, bad_f, sh, sev)
            pl = q.feats(ext, pool_f, sh, sev)
            pl_mom = [b2.image_moments(x) for x in pl]
            tp = np.array([p.parent.name for p in bad_f])
            for k in KS:
                for d in range(DRAWS):
                    idx = np.random.default_rng(1000 * k + d).permutation(len(pool_f))[:k]
                    tm = b2.pool([pl_mom[i] for i in idx])
                    for variant, mode in (("none", "none"), ("b2a", "mean"), ("b2b", "meanstd")):
                        a = (lambda x: x) if mode == "none" else (lambda x, m=mode: b2.align(x, m, tm, ref))
                        sg, sb, sp = (image_scores(a(x), bank) for x in (tg, tb, pl[idx]))
                        thr = conformal_threshold(sp, q.ALPHA)
                        for t in types:
                            m = tp == t
                            y = np.r_[np.zeros(len(sg)), np.ones(m.sum())]
                            rows.append({"cat": cat, "shift": key, "variant": variant, "k": k, "draw": d, "dtype": t,
                                         "n_def": int(m.sum()), "auroc": roc_auc_score(y, np.r_[sg, sb[m]]),
                                         "tpr": float(np.mean(sb[m] > thr)), "fpr": float(np.mean(sg > thr))})
            print(cat, key, "done", flush=True)
            del tg, tb, pl
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
