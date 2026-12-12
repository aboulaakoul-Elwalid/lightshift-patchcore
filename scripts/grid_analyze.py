"""Analyse results/grid/scores_*.pkl: main table with paired bootstrap CIs, per-category table, ablations.

Bootstrap (R=300): in every (seed, category, condition) cell the good and the defective test images are resampled
with replacement (same indices for all variants and draws -> paired). Metrics are averaged over the 5 target draws,
over shifted conditions (families x severities 2-4) and over seeds/categories; the CI is the 2.5-97.5 percentile.
Outputs results/grid/summary.json
"""
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

REPO = Path(__file__).resolve().parents[1]
G = REPO / "results" / "grid"
R = 300
VARIANTS = [  # (label, variant key, config, threshold)
    ("vanilla, source threshold", "none", "B0|both|25", "src"),
    ("B1 (equal-memory augmented bank), source threshold", "none", "B1|both|25", "src"),
    ("B2-instance (no target data), source threshold", "b2inst", "B0|both|25", "src"),
    ("B3 only (vanilla scores)", "none", "B0|both|25", "b3"),
    ("B1 + B3", "none", "B1|both|25", "b3"),
    ("B2a (mean) + B3", "b2a", "B0|both|25", "b3"),
    ("B2b (mean+std) + B3", "b2b", "B0|both|25", "b3"),
    ("B2-instance + B3", "b2inst", "B0|both|25", "b3"),
    ("B2-CORAL (covariance) + B3", "coral", "B0|both|25", "b3"),
    ("B1 + B2a + B3", "b2a", "B1|both|25", "b3"),
]


def load():
    recs = {}
    for p in sorted(G.glob("scores_*.pkl")):
        for (seed, cat, cond, variant, cfg, draw), v in pickle.load(open(p, "rb")).items():
            recs.setdefault((seed, cat, cond), {}).setdefault((variant, cfg), []).append(v)
    return recs


def metrics_boot(sg, sb, thr, gi, bi):
    """sg (ng,), sb (nb,), thr scalar, gi (R,ng) bi (R,nb) index arrays -> dict of (R,) arrays."""
    g, b = sg[gi], sb[bi]  # (R,ng),(R,nb)
    gt = (g[:, :, None] < b[:, None, :]).mean((1, 2)) + 0.5 * (g[:, :, None] == b[:, None, :]).mean((1, 2))
    fpr, tpr = (g > thr).mean(1), (b > thr).mean(1)
    ng, nb = g.shape[1], b.shape[1]
    tp, fp = tpr * nb, fpr * ng
    f1 = np.where(tp + fp > 0, 2 * tp / np.maximum(2 * tp + fp + (nb - tp), 1e-9), 0.0)
    return {"auroc": gt, "fpr": fpr, "tpr": tpr, "f1": f1}


def agg(recs, label, variant, cfg, thr, conds, cats=None, rng=None, seeds=None):
    acc = {m: [] for m in ("auroc", "fpr", "tpr", "f1")}
    ap = []
    for (seed, cat, cond), d in recs.items():
        if (variant, cfg) not in d or (conds and not conds(cond)) or (cats and cat not in cats) or (seeds is not None and seed not in seeds):
            continue
        ng, nb = len(d[(variant, cfg)][0]["sg"]), len(d[(variant, cfg)][0]["sb"])
        r2 = np.random.default_rng(hash((seed, cat, cond)) % 2**32)
        gi, bi = r2.integers(0, ng, (R, ng)), r2.integers(0, nb, (R, nb))
        cell = {m: [] for m in acc}
        for v in d[(variant, cfg)]:
            t = v["thr_src"] if thr == "src" else v["thr_b3"]
            mm = metrics_boot(v["sg"].astype(np.float64), v["sb"].astype(np.float64), t, gi, bi)
            for m in acc:
                cell[m].append(mm[m])
            ap.append(average_precision_score(np.r_[np.zeros(ng), np.ones(nb)], np.r_[v["sg"], v["sb"]]))
        for m in acc:
            acc[m].append(np.mean(cell[m], 0))
    return {m: np.mean(acc[m], 0) for m in acc if acc[m]}, float(np.mean(ap)) if ap else None, len(acc["auroc"])


def ci(x):
    return [float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    recs = load()
    shifted = lambda c: c != "clean"  # noqa: E731
    out = {"n_cells": len(recs), "main": {}, "per_cat": {}, "paired": {}, "ablation": {}}
    base_res, _, _ = agg(recs, "", "none", "B0|both|25", "b3", shifted)
    for label, v, cfg, thr in VARIANTS:
        res, ap, n = agg(recs, label, v, cfg, thr, shifted)
        if not res:
            continue
        per_seed = {m: [float(np.mean(agg(recs, label, v, cfg, thr, shifted, seeds={sd})[0][m])) for sd in (0, 1, 2)] for m in ("auroc", "fpr", "tpr")}
        out["main"][label] = {**{m: ci(res[m]) for m in res}, "ap": ap, "cells": n,
                              "seed_sd": {m: float(np.std(per_seed[m], ddof=1)) for m in per_seed}, "seed_means": per_seed}
        out["paired"][label] = {m: ci(res[m] - base_res[m]) for m in ("auroc", "tpr", "fpr", "f1")}
    for cat in ("bottle", "hazelnut", "leather"):
        out["per_cat"][cat] = {}
        for label, v, cfg, thr in VARIANTS:
            res, ap, n = agg(recs, label, v, cfg, thr, shifted, cats={cat})
            if res:
                out["per_cat"][cat][label] = {m: float(np.mean(res[m])) for m in res} | {"ap": ap}
    # clean control (alignment must not hurt)
    out["clean"] = {}
    for label, v, cfg, thr in VARIANTS:
        res, ap, n = agg(recs, label, v, cfg, thr, lambda c: c == "clean")
        if res:
            out["clean"][label] = {m: ci(res[m]) for m in res}
    # ablations: conditions clean + severity 3
    sev3 = lambda c: c == "clean" or c.endswith("-s3")  # noqa: E731
    for name, cfgs in {"layers": ["B0|l2|25", "B0|l3|25", "B0|both|25"],
                       "coreset": ["B0|both|1", "B0|both|10", "B0|both|25", "B1|both|1", "B1|both|10", "B1|both|25"]}.items():
        out["ablation"][name] = {}
        for cfg in cfgs:
            for v, thr in (("none", "src"), ("none", "b3"), ("b2a", "b3")):
                res, ap, n = agg(recs, "", v, cfg, thr, sev3)
                if res:
                    out["ablation"][name][f"{cfg}|{v}|{thr}"] = {m: ci(res[m]) for m in res} | {"cells": n}
    (G / "summary.json").write_text(json.dumps(out, indent=1))
    for k, v in out["main"].items():
        print(f"{k:55s} AUROC {v['auroc'][0]:.3f} [{v['auroc'][1]:.3f},{v['auroc'][2]:.3f}] FPR {v['fpr'][0]:.3f} TPR {v['tpr'][0]:.3f} F1 {v['f1'][0]:.3f} AP {v['ap']:.3f}")


if __name__ == "__main__":
    main()
