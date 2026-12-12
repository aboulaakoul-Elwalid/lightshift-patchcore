"""Generality (sujet 4.1 VisA, QR6 logical anomalies): the same pipeline on VisA and MVTec LOCO (logical + structural anomalies).

Per dataset/category/seed: train/good split 60% bank / 10% source calibration / 30% target pool; test = normal vs anomalous.
Conditions: clean + 5 shift families at severity 3. Variants: vanilla (source threshold and B3, k=10, 5 draws) and B2a+B3.
LOCO: AUROC is reported separately for logical and structural anomalies. Output results/generality/rows.csv
Usage: generality.py visa candle capsules ... | generality.py loco juice_bottle ...
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_grid as g  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES  # noqa: E402

COLD = Path("/mnt/cold/lightshift-data")
OUT = g.q.REPO / "results" / "generality"
OUT.mkdir(exist_ok=True)
ALPHA, K, DRAWS, SEEDS, SEV = 0.1, 10, 5, (0, 1), 3
MAXTRAIN = 300  # cap on normal training images per category (GPU memory on the shared machine)


def load(ds, cat):
    """-> train_good, test_good, test_bad, bad_type (list aligned with test_bad)"""
    if ds == "visa":
        import pandas as pd
        root = COLD / "VisA"
        d = pd.read_csv(root / "split_csv" / "1cls.csv")
        d = d[d.object == cat]
        P = lambda s: [root / p for p in s]  # noqa: E731
        tr = sorted(P(d[d.split == "train"].image))
        te = d[d.split == "test"]
        return tr, sorted(P(te[te.label == "normal"].image)), sorted(P(te[te.label == "anomaly"].image)), None
    root = COLD / "loco" / "mvtec_loco_anomaly_detection" / cat
    if not root.exists():
        root = COLD / "loco" / cat
    tr = sorted((root / "train" / "good").glob("*.png"))
    good = sorted((root / "test" / "good").glob("*.png"))
    lo = sorted((root / "test" / "logical_anomalies").glob("*.png"))
    st = sorted((root / "test" / "structural_anomalies").glob("*.png"))
    return tr, good, lo + st, ["logical"] * len(lo) + ["structural"] * len(st)


def main():
    ds, cats = sys.argv[1], sys.argv[2:]
    ext, rows = Extractor(), []
    for cat in cats:
        tr, good, bad, btype = load(ds, cat)
        if len(tr) > MAXTRAIN:
            tr = [tr[i] for i in sorted(np.random.default_rng(0).permutation(len(tr))[:MAXTRAIN])]
        print(ds, cat, len(tr), len(good), len(bad), flush=True)
        for seed in SEEDS:
            idx = np.random.default_rng(seed).permutation(len(tr))
            b, c = int(0.6 * len(tr)), int(0.7 * len(tr))
            bank_f, cal_f, pool_f = ([tr[i] for i in ii] for ii in (idx[:b], idx[b:c], idx[c:]))
            braw = g.feats(ext, bank_f, None, 0, seed)
            ref = b2.pool([b2.image_moments(x) for x in braw])
            bank = build_bank(list(braw), 0.25, seed)
            thr_src = conformal_threshold(image_scores(g.feats(ext, cal_f, None, 0, seed), bank), ALPHA)
            for fam in ["clean"] + list(SHIFT_FAMILIES):
                sh = None if fam == "clean" else fam
                tg, tb, pl = (g.feats(ext, p, sh, SEV, seed) for p in (good, bad, pool_f))
                pm = [b2.image_moments(x) for x in pl]
                y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
                for variant in ("none", "b2a"):
                    for d in range(DRAWS):
                        ii = np.random.default_rng(1000 * K + d + 17 * seed).permutation(len(pool_f))[:K]
                        if variant == "none":
                            f = lambda x: x  # noqa: E731
                        else:
                            tm = b2.pool([pm[i] for i in ii])
                            f = lambda x, t=tm: b2.align(x, "mean", t, ref)  # noqa: E731
                        sg, sb, sp = (image_scores(f(x), bank) for x in (tg, tb, pl))
                        thr = conformal_threshold(sp[ii], ALPHA)
                        r = {"ds": ds, "cat": cat, "seed": seed, "shift": fam, "variant": variant, "draw": d, "n_good": len(tg), "n_bad": len(tb),
                             "auroc": roc_auc_score(y, np.r_[sg, sb]), "fpr_src": float(np.mean(sg > thr_src)),
                             "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))}
                        if btype:
                            for t in ("logical", "structural"):
                                m = np.array([x == t for x in btype])
                                r[f"auroc_{t}"] = roc_auc_score(np.r_[np.zeros(len(tg)), np.ones(int(m.sum()))], np.r_[sg, sb[m]]) if m.any() else float("nan")
                        rows.append(r)
                print(ds, cat, seed, fam, "done", flush=True)
    out = OUT / f"rows_{ds}_{'_'.join(cats)}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("done", out)


if __name__ == "__main__":
    main()
