"""Is the high false-alarm rate of B2-CORAL (and B2b) an in-sample calibration bias?

The k photos that fit the alignment are also the photos that set the B3 threshold. A flexible alignment (CORAL fits a 1536x1536 covariance
from ~2560 patches) makes those photos unusually 'normal', so the threshold is too low for new photos.
Check: align with k=10 photos, but set the threshold on 10 OTHER held-out target photos (cross-fitting). bottle/hazelnut/leather, seed 0,
brightness-3 / shading-3 / color_temp-3, 5 draws. Outputs results/insample/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402

OUT = q.REPO / "results" / "insample"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA = 10, 5, 0.1


def main():
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, _, pool_f, good_f, bad_f = q.split(cat)
        braw = q.feats(ext, bank_f)
        ref = b2.pool([b2.image_moments(x) for x in braw])
        cr_half = b2._sym_pow(b2.cov_moments(list(braw), shrink=0.1).cov, 0.5).float()
        bank = build_bank(list(braw), 0.25, q.SEED)
        del braw
        for fam, sev in [("brightness", 3), ("shading", 3), ("color_temp", 3)]:
            tg, pl = q.feats(ext, good_f, fam, sev), q.feats(ext, pool_f, fam, sev)
            pm = [b2.image_moments(x) for x in pl]
            for d in range(DRAWS):
                perm = np.random.default_rng(1000 * K + d).permutation(len(pool_f))
                fit, held = perm[:K], perm[K:2 * K]
                tm = b2.pool([pm[i] for i in fit])
                ct = b2.cov_moments([pl[i] for i in fit], shrink=0.1)
                T = b2._sym_pow(ct.cov, -0.5).float() @ cr_half
                fns = {"none": lambda x: x, "b2a": lambda x: b2.align(x, "mean", tm, ref), "b2b": lambda x: b2.align(x, "meanstd", tm, ref),
                       "coral": lambda x: (x - ct.mean) @ T + ref.mean}
                for v, fn in fns.items():
                    sg = image_scores(fn(tg), bank)
                    s_fit, s_held = image_scores(fn(pl[fit]), bank), image_scores(fn(pl[held]), bank)
                    rows.append({"cat": cat, "shift": f"{fam}-s{sev}", "variant": v, "draw": d,
                                 "fpr_insample": float(np.mean(sg > conformal_threshold(s_fit, ALPHA))),
                                 "fpr_heldout": float(np.mean(sg > conformal_threshold(s_held, ALPHA))),
                                 "mean_score_fit": float(s_fit.mean()), "mean_score_held": float(s_held.mean())})
            print(cat, fam, "done", flush=True)
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
