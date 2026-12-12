"""B4 (sujet 4.3): a model of a different nature - Reverse Distillation (Deng & Li, CVPR 2022), trained with anomalib's torch modules.

Trained per category on the 60% bank images (same split as the other experiments, seed 0), 100 epochs, Adam lr 5e-3 betas (0.5, 0.99), batch 16.
Evaluated like the other models: source threshold (conformal on the 10% calibration images), B3 threshold (conformal on k=10 shifted target
photos, 5 draws), conditions clean + severity 3 of the five families. B2 alignment is not applicable (no memory bank / frozen feature statistics
to align), so the comparison is vanilla vs B3. Outputs results/rd/rows.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from anomalib.models.image.reverse_distillation.anomaly_map import AnomalyMapGenerationMode
from anomalib.models.image.reverse_distillation.loss import ReverseDistillationLoss
from anomalib.models.image.reverse_distillation.torch_model import ReverseDistillationModel
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES, shifted_pil  # noqa: E402

OUT = q.REPO / "results" / "rd"
OUT.mkdir(exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import os
MICRO = int(os.environ.get("RD_MICRO", 16))
EPOCHS, BS, K, DRAWS, ALPHA = int(os.environ.get("RD_EPOCHS", 100)), 16, 10, 5, 0.1
TF = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load(paths, fam=None, sev=0):
    xs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if fam:
            img = shifted_pil(img, fam, sev, rng_seed=q.SEED)
        xs.append(TF(img))
    return torch.stack(xs)


@torch.no_grad()
def scores(model, x):
    model.eval()
    out = []
    for i in range(0, len(x), 16):
        out.append(model(x[i:i + 16].to(DEV)).pred_score.float().reshape(-1).cpu())
    return torch.cat(out).numpy()


def train(x):
    torch.manual_seed(0)
    m = ReverseDistillationModel("wide_resnet50_2", (256, 256), ["layer1", "layer2", "layer3"], AnomalyMapGenerationMode.ADD).to(DEV)
    params = list(m.decoder.parameters()) + list(m.bottleneck.parameters())
    opt = torch.optim.Adam(params, lr=5e-3, betas=(0.5, 0.99))
    loss_fn = ReverseDistillationLoss()
    t0 = time.time()
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            for j in range(0, len(idx), MICRO):  # gradient accumulation: same effective batch with less GPU memory
                xb = x[idx[j:j + MICRO]].to(DEV)
                enc, dec = m(xb)
                loss = loss_fn(enc, dec) * len(xb) / len(idx)
                loss.backward()
                tot += float(loss)
            opt.step()
        if ep % 20 == 0 or ep == EPOCHS - 1:
            print(f"  epoch {ep} loss {tot:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return m


def main():
    rows = []
    for cat in ["bottle", "hazelnut", "leather"]:
        bank_f, cal_f, pool_f, good_f, bad_f = q.split(cat)
        model = train(load(bank_f))
        thr_src = conformal_threshold(scores(model, load(cal_f)), ALPHA)
        for fam, sev in [("clean", 0)] + [(f, 3) for f in SHIFT_FAMILIES]:
            key = fam if fam == "clean" else f"{fam}-s{sev}"
            sh = None if fam == "clean" else fam
            sg, sb, sp = (scores(model, load(p, sh, sev)) for p in (good_f, bad_f, pool_f))
            y = np.r_[np.zeros(len(sg)), np.ones(len(sb))]
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d).permutation(len(pool_f))[:K]
                thr = conformal_threshold(sp[idx], ALPHA)
                rows.append({"cat": cat, "shift": key, "draw": d, "auroc": roc_auc_score(y, np.r_[sg, sb]),
                             "fpr_src": float(np.mean(sg > thr_src)), "tpr_src": float(np.mean(sb > thr_src)),
                             "fpr_b3": float(np.mean(sg > thr)), "tpr_b3": float(np.mean(sb > thr))})
            print(cat, key, "done", flush=True)
    with (OUT / ("rows.csv" if EPOCHS == 100 else f"rows_e{EPOCHS}.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
