"""B5: class-agnostic object crop (+ higher input size) before PatchCore, on AD 2 can and vial.

The crop is NOT defect-aware: background colour = median of the image border pixels; foreground = pixels whose
colour distance to that background exceeds an Otsu threshold; crop = bounding box of the foreground + 5% margin.
Variants (image AUROC on test_public, all lighting conditions pooled): size in {256, 512} x crop in {none, object}.
Bank: 150 random train/good images (same subset for all variants; coreset 25%). Outputs results/b5/rows.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402

AD2 = Path("/mnt/data-ssd/mvtec-ad-2")
OUT = q.REPO / "results" / "b5"
OUT.mkdir(exist_ok=True)
NBANK = 150


def otsu(v):
    h, e = np.histogram(v, bins=64)
    h = h.astype(float)
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m = np.cumsum(h * e[:-1])
    mu0 = m / np.maximum(w0, 1)
    mu1 = (m[-1] - m) / np.maximum(w1, 1)
    return e[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)]


def obj_box(img: Image.Image):
    a = np.asarray(img.convert("RGB").resize((256, 256 * img.height // img.width or 1)), dtype=np.float32)
    h, w = a.shape[:2]
    b = max(2, h // 20)
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    d = np.linalg.norm(a - np.median(border, 0), axis=2)
    m = d > otsu(d.ravel())
    ys, xs = np.where(m)
    if len(ys) < 50:
        return (0, 0, img.width, img.height)
    sx, sy = img.width / w, img.height / h
    x0, x1, y0, y1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    return (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(img.width, x1 + mx)), int(min(img.height, y1 + my)))


def load(p, crop):
    img = Image.open(p).convert("RGB")
    box = obj_box(img) if crop else None
    area = 1.0 if box is None else (box[2] - box[0]) * (box[3] - box[1]) / (img.width * img.height)
    return (img.crop(box) if box else img), area


def run(cat):
    r = AD2 / cat
    tr = sorted((r / "train/good").glob("*.png"))
    tr = [tr[i] for i in np.random.default_rng(0).permutation(len(tr))[:NBANK]]
    good, bad = sorted((r / "test_public/good").glob("*.png")), sorted((r / "test_public/bad").glob("*.png"))
    out = {}
    for size in (256, 512):
        ext = Extractor(size=size)
        for crop in (False, True):
            f = lambda ps: torch.stack([ext.raw(load(p, crop)[0]) for p in ps])  # noqa: E731
            bank = build_bank(list(f(tr)), 0.25, 0)
            sg, sb = image_scores(f(good), bank), image_scores(f(bad), bank)
            y = np.r_[np.zeros(len(sg)), np.ones(len(sb))]
            area = float(np.mean([load(p, True)[1] for p in good[:30]])) if crop else 1.0
            out[f"{size}_{'crop' if crop else 'full'}"] = {"auroc": float(roc_auc_score(y, np.r_[sg, sb])),
                                                          "n_good": len(sg), "n_bad": len(sb), "mean_crop_area": area,
                                                          "bank_shape": list(bank.shape)}
            print(cat, size, crop, out[f"{size}_{'crop' if crop else 'full'}"], flush=True)
    return out


if __name__ == "__main__":
    res = {c: run(c) for c in sys.argv[1:] or ["can", "vial"]}
    (OUT / "rows.json").write_text(json.dumps(res, indent=1))
    print("done")
