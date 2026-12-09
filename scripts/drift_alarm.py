"""Drift alarm with a bootstrapped null (issue #2: a fixed 3x-baseline rule is weak on leather).

stat(batch) = mean over channels of |mu_batch - mu_ref| / sd_ref, batch = k=10 images.
Null  : 500 random clean batches of the target pool  -> alarm limit = 95th percentile; z = (stat - mean) / sd of the null.
Rule A: stat > 3 x mean(null)            (the fixed rule from issue #2)
Rule B: stat > 95th percentile of the null (bootstrapped null)
Per condition (family x severity 1..5): 100 shifted batches; condition flagged if > 50% of batches exceed the limit.
Harm label (from results/qr1/qr1_rows.csv): fpr_src >= 0.3 at the clean threshold.
Outputs results/drift_alarm/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.patchcore import Extractor  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES  # noqa: E402

OUT = q.REPO / "results" / "drift_alarm"
OUT.mkdir(exist_ok=True)
K = 10


def main():
    qr1 = {(r["cat"], r["family"], int(r["sev"])): float(r["fpr_src"]) for r in csv.DictReader(open(q.REPO / "results/qr1/qr1_rows.csv"))}
    ext, rows = Extractor(), []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, _, pool_f, _, _ = q.split(cat)
        ref = b2.pool([b2.image_moments(x) for x in q.feats(ext, bank_f)])
        sd = torch.sqrt(ref.var + 1e-6)
        def stats(pm, n_draw, seed):
            rng = np.random.default_rng(seed)
            out = []
            for _ in range(n_draw):
                idx = rng.permutation(len(pm))[:K]
                m = b2.pool([pm[i] for i in idx])
                out.append(float(((m.mean - ref.mean).abs() / sd).mean()))
            return np.array(out)
        clean = [b2.image_moments(x) for x in q.feats(ext, pool_f)]
        null = stats(clean, 500, 1)
        lim_a, lim_b = 3 * null.mean(), float(np.quantile(null, 0.95))
        print(cat, "null mean", null.mean(), "p95", lim_b, flush=True)
        for fam in SHIFT_FAMILIES:
            for sev in range(1, 6):
                pm = [b2.image_moments(x) for x in q.feats(ext, pool_f, fam, sev)]
                s = stats(pm, 100, 2)
                rows.append({"cat": cat, "family": fam, "sev": sev, "stat_mean": s.mean(), "z": (s.mean() - null.mean()) / null.std(),
                             "flag_A": float(np.mean(s > lim_a)), "flag_B": float(np.mean(s > lim_b)),
                             "fpr_src": qr1[(cat, fam, sev)], "null_mean": null.mean(), "lim_a": lim_a, "lim_b": lim_b})
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
