"""B1 ablation (sujet 4.5, item 4): augmentation families ONE AT A TIME, equal memory.

For each family f in {gamma, brightness, contrast, color_temp, shading} a bank is built from the same bank images, half of them
(random) shifted by f with a random severity 1-4, half clean; same coreset fraction (25%) and size as the plain bank. Each bank (and the plain bank)
is evaluated on every test family at severity 3 (+ clean): AUROC, FPR at the source threshold, FPR/TPR with B3 (k=10, 3 draws).
Seeds 0 and 1. Outputs results/b1family/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_grid as g  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES, shifted_pil  # noqa: E402

OUT = g.q.REPO / "results" / "b1family"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA = 10, 3, 0.1


def aug_one(ext, bank_f, fam, seed):
    rng = np.random.default_rng(seed + 11)
    out = []
    for p in bank_f:
        img = Image.open(p).convert("RGB")
        if rng.random() < 0.5:
            img = shifted_pil(img, fam, int(rng.integers(1, 5)), rng_seed=seed)
        out.append(ext.raw(img))
    return torch.stack(out)


def main():
    ext, rows = Extractor(), []
    for seed in (0, 1):
        for cat in ["bottle", "hazelnut", "leather"]:
            bank_f, cal_f, pool_f, good_f, bad_f = g.split(cat, seed)
            cal = g.feats(ext, cal_f, None, 0, seed)
            banks = {"plain": build_bank(list(g.feats(ext, bank_f, None, 0, seed)), 0.25, seed)}
            for f in SHIFT_FAMILIES:
                banks[f] = build_bank(list(aug_one(ext, bank_f, f, seed)), 0.25, seed)
            thr_src = {k: conformal_threshold(image_scores(cal, b), ALPHA) for k, b in banks.items()}
            for tf in ["clean"] + list(SHIFT_FAMILIES):
                sh = None if tf == "clean" else tf
                tg, tb, pl = (g.feats(ext, p, sh, 3, seed) for p in (good_f, bad_f, pool_f))
                y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
                for bk, bank in banks.items():
                    sg, sb, sp = (image_scores(x, bank) for x in (tg, tb, pl))
                    for d in range(DRAWS):
                        idx = np.random.default_rng(1000 * K + d + 17 * seed).permutation(len(pool_f))[:K]
                        thr = conformal_threshold(sp[idx], ALPHA)
                        rows.append({"seed": seed, "cat": cat, "train_family": bk, "test_family": tf, "draw": d,
                                     "auroc": roc_auc_score(y, np.r_[sg, sb]), "fpr_src": float(np.mean(sg > thr_src[bk])),
                                     "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))})
                print(seed, cat, tf, "done", flush=True)
    with (OUT / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
