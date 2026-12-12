"""Reproduction check for a third party (sujet GO/NO-GO 3). Needs only MVTec AD `bottle` (set MVT in scripts/qr4_ncurve.py) and the repo.
Runs the in-house pipeline (src/lightshift) on bottle, seed 0: vanilla image AUROC (clean and shading severity 3), false-alarm rate at the source threshold,
and B3 (k = 10, 5 draws) false-alarm / detection rates, then compares with results/repro/expected_bottle.json (tolerance 0.02, GPU/CPU float differences).
Usage:  python scripts/repro_check.py            # compare      |      python scripts/repro_check.py --write-expected
Writes results/repro/last_run.json. Exit code 0 = PASS."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_grid as g  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402

OUT = g.q.REPO / "results" / "repro"
OUT.mkdir(parents=True, exist_ok=True)
TOL, ALPHA, K, DRAWS, SEED, CAT = 0.02, 0.1, 10, 5, 0, "bottle"


def run():
    ext = Extractor()
    bank_f, cal_f, pool_f, good_f, bad_f = g.split(CAT, SEED)
    bank = build_bank(list(g.feats(ext, bank_f, None, 0, SEED)), 0.25, SEED)
    thr_src = conformal_threshold(image_scores(g.feats(ext, cal_f, None, 0, SEED), bank), ALPHA)
    res = {}
    for name, fam in (("clean", None), ("shading_s3", "shading")):
        tg, tb, pl = (g.feats(ext, p, fam, 3, SEED) for p in (good_f, bad_f, pool_f))
        sg, sb, sp = (image_scores(x, bank) for x in (tg, tb, pl))
        y = np.r_[np.zeros(len(sg)), np.ones(len(sb))]
        fpr, tpr = [], []
        for d in range(DRAWS):
            idx = np.random.default_rng(1000 * K + d + 17 * SEED).permutation(len(pool_f))[:K]
            thr = conformal_threshold(sp[idx], ALPHA)
            fpr.append(float(np.mean(sg > thr)))
            tpr.append(float(np.mean(sb > thr)))
        res[name] = {"auroc": float(roc_auc_score(y, np.r_[sg, sb])), "fpr_source": float(np.mean(sg > thr_src)),
                     "fpr_b3": float(np.mean(fpr)), "tpr_b3": float(np.mean(tpr))}
    return res


if __name__ == "__main__":
    res = run()
    (OUT / "last_run.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if "--write-expected" in sys.argv:
        (OUT / "expected_bottle.json").write_text(json.dumps(res, indent=1))
        print("expected written")
        sys.exit(0)
    exp = json.loads((OUT / "expected_bottle.json").read_text())
    bad = [(c, m, exp[c][m], res[c][m]) for c in exp for m in exp[c] if abs(exp[c][m] - res[c][m]) > TOL]
    print("PASS" if not bad else f"FAIL {bad}")
    sys.exit(1 if bad else 0)
