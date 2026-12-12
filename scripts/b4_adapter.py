"""B4 as defined in the sujet: a small learned residual adapter (1x1 convolution = per-patch linear map) on FROZEN features,
trained with a contrastive loss between two photometric versions of the same normal patch. No target data.

adapter(f) = f + W f  (W zero-initialised; low-rank W = U V^T with rank r in {64, 256} or full rank), applied before L2 normalisation, to bank and test.
Training: bank images, each extracted under 3 random photometric versions (random family, severity 1-4, or clean); loss = InfoNCE between
the adapted features of version a and version b of the SAME patch position (256 positions per image; negatives: other positions of the same
image and the same position in other images). 200 steps, Adam 1e-3, temperature 0.1. Ablation of the sujet (size/depth): rank 64 / 256 / full; 2 layers (MLP) vs 1.
Evaluation as elsewhere: bank rebuilt on adapted features, source threshold and B3 (k=10, 3 draws), conditions clean + severity 3, seed 0.
Outputs results/b4adapter/rows.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_grid as g  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES, shifted_pil  # noqa: E402

OUT = g.q.REPO / "results" / "b4adapter"
OUT.mkdir(exist_ok=True)
K, DRAWS, ALPHA, STEPS, TEMP = 10, 3, 0.1, 200, 0.1
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Adapter(torch.nn.Module):
    def __init__(self, c=1536, rank=None, deep=False):
        super().__init__()
        r = rank or c
        self.u = torch.nn.Linear(c, r, bias=False)
        self.v = torch.nn.Linear(r, c, bias=False)
        torch.nn.init.zeros_(self.v.weight)
        self.deep = deep
        if deep:
            self.u2 = torch.nn.Linear(r, r, bias=False)

    def forward(self, x):
        h = self.u(x)
        if self.deep:
            h = self.u2(torch.relu(h))
        return x + self.v(h)


def versions(ext, paths, seed, n=3):
    rng = np.random.default_rng(seed + 31)
    out = []
    for _ in range(n):
        v = []
        for p in paths:
            img = Image.open(p).convert("RGB")
            if rng.random() < 0.85:
                img = shifted_pil(img, SHIFT_FAMILIES[rng.integers(5)], int(rng.integers(1, 5)), rng_seed=seed)
            v.append(ext.raw(img))
        out.append(torch.stack(v))
    return torch.stack(out)  # (n, N, P, C)


def train(vs, rank, deep):
    torch.manual_seed(0)
    mu, sd = vs.mean((0, 1, 2)), vs.std((0, 1, 2)) + 1e-6
    ad = Adapter(vs.shape[-1], rank, deep).to(DEV)
    opt = torch.optim.Adam(ad.parameters(), lr=1e-3)
    n, N, P, C = vs.shape
    for step in range(STEPS):
        a, b = np.random.choice(n, 2, replace=False)
        idx = torch.randint(0, N, (16,))
        xa, xb = ((vs[a, idx] - mu) / sd).to(DEV), ((vs[b, idx] - mu) / sd).to(DEV)  # (16,P,C)
        za, zb = F.normalize(ad(xa).reshape(-1, C), dim=-1), F.normalize(ad(xb).reshape(-1, C), dim=-1)
        sub = torch.randperm(za.shape[0], device=DEV)[:1024]
        logits = za[sub] @ zb.T / TEMP
        loss = F.cross_entropy(logits, sub)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ad.eval(), mu, sd


@torch.no_grad()
def apply(ad, mu, sd, raw):
    out = torch.empty_like(raw)
    for i in range(raw.shape[0]):
        out[i] = ad(((raw[i] - mu) / sd).to(DEV))
    return out


def main():
    ext, rows, seed = Extractor(), [], 0
    for cat in (sys.argv[1:] or ["bottle", "hazelnut", "leather"]):
        bank_f, cal_f, pool_f, good_f, bad_f = g.split(cat, seed)
        clean = g.feats(ext, bank_f, None, 0, seed)
        cal = g.feats(ext, cal_f, None, 0, seed)
        vs = versions(ext, bank_f, seed)
        cfgs = {"none": None, "r64": (64, False), "r256": (256, False), "full": (None, False), "r256-deep": (256, True)}
        models = {}
        for name, c in cfgs.items():
            if c is None:
                models[name] = (lambda x: x, build_bank(list(clean), 0.25, seed))
            else:
                ad, mu, sd = train(vs, *c)
                f = lambda x, ad=ad, mu=mu, sd=sd: apply(ad, mu, sd, x)  # noqa: E731
                models[name] = (f, build_bank(list(f(clean)), 0.25, seed))
            print(cat, name, "trained", flush=True)
        thr_src = {k: conformal_threshold(image_scores(f(cal), b), ALPHA) for k, (f, b) in models.items()}
        for tf in ["clean"] + list(SHIFT_FAMILIES):
            sh = None if tf == "clean" else tf
            tg, tb, pl = (g.feats(ext, p, sh, 3, seed) for p in (good_f, bad_f, pool_f))
            y = np.r_[np.zeros(len(tg)), np.ones(len(tb))]
            for name, (f, bank) in models.items():
                sg, sb, sp = (image_scores(f(x), bank) for x in (tg, tb, pl))
                for d in range(DRAWS):
                    idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                    thr = conformal_threshold(sp[idx], ALPHA)
                    rows.append({"cat": cat, "adapter": name, "shift": tf, "draw": d, "auroc": roc_auc_score(y, np.r_[sg, sb]),
                                 "fpr_src": float(np.mean(sg > thr_src[name])), "tpr_src": float(np.mean(sb > thr_src[name])),
                                 "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))})
            print(cat, tf, "done", flush=True)
        models.clear(); torch.cuda.empty_cache()
    with (OUT / f"rows_{'_'.join(sys.argv[1:]) or 'all'}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
