"""Génère data/metrics_history.csv à partir du vrai modèle LightShift.

Chaque lot contient de vraies images de test MVTec AD (15 bonnes, 5 défectueuses), scorées par les trois
pipelines. La chronologie est simulée : la lumière est normale sur les 8 premiers lots, puis la luminosité
dérive par paliers (sévérité 1 à 4).

    python src/periodic_metrics.py            # recrée l'historique (24 lots par catégorie)
    python src/periodic_metrics.py --append   # ajoute un lot (pour tester l'actualisation automatique)

Variable LIGHTSHIFT_MVTEC_AD : dossier MVTec AD. Banques mémoire : app/banks/ (scripts/export_banks.py).
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from lightshift import b2
from lightshift.b3 import conformal_threshold
from lightshift.patchcore import Extractor, image_scores
from lightshift.shift import shifted_pil

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "metrics_history.csv"
MVTEC = Path(os.environ.get("LIGHTSHIFT_MVTEC_AD", "/mnt/data-ssd/mvtec_ad_full"))
CATEGORIES = ["bottle", "hazelnut", "leather"]
FAMILY, ALPHA, N_GOOD, N_BAD, N_CALIB = "brightness", 0.1, 15, 5, 10
SCHEDULE = [0] * 8 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4  # sévérité par lot


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    tn = int((~pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(truth), "precision": precision, "recall": recall, "f1_score": f1,
        "num_predictions": len(truth), "num_labels_received": len(truth),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", action="store_true", help="ajoute un seul lot à l'historique existant")
    ap.add_argument("--severity", type=int, choices=range(5), default=4, help="sévérité du lot ajouté")
    args = ap.parse_args()

    ext = Extractor(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    @lru_cache(maxsize=None)
    def raw(path: str, sev: int) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return ext.raw(shifted_pil(img, FAMILY, sev, rng_seed=0) if sev else img).cpu()

    old = pd.read_csv(OUT, parse_dates=["timestamp"]) if args.append else None
    if args.append:
        schedule, times = [args.severity], [datetime.now().replace(microsecond=0)]
        first = old["batch"].max() + 1
    else:
        schedule, first = SCHEDULE, 1
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        times = [now - timedelta(hours=len(schedule) - 1 - i) for i in range(len(schedule))]

    rows = []
    for c, cat in enumerate(CATEGORIES):
        bank = torch.load(REPO / "app" / "banks" / f"{cat}.pt", map_location="cpu", weights_only=False)
        mem = bank["bank"].float().to(ext.device)
        ref = b2.Moments(bank["ref_mean"], bank["ref_var"])
        good = sorted(str(p) for p in (MVTEC / cat / "test" / "good").glob("*.png"))
        bad = sorted(str(p) for p in (MVTEC / cat / "test").glob("*/*.png") if p.parent.name != "good")
        calib = sorted(str(p) for p in (REPO / "app" / "static" / "calib" / cat).glob("*.jpg"))[:N_CALIB]
        if not good or not bad:
            raise SystemExit(f"images de test introuvables pour {cat} sous {MVTEC}")

        def score(items: list[torch.Tensor]) -> np.ndarray:
            return image_scores(torch.stack(items).to(ext.device), mem)

        calibrated: dict[int, tuple] = {}
        for i, (sev, ts) in enumerate(zip(schedule, times)):
            if sev not in calibrated:
                cal = [raw(p, sev) for p in calib]
                tgt = b2.pool([b2.image_moments(r) for r in cal])
                thr_b3 = conformal_threshold(score(cal), ALPHA)
                thr_b2 = conformal_threshold(score([b2.align(r, "mean", tgt, ref) for r in cal]), ALPHA)
                calibrated[sev] = (tgt, thr_b3, thr_b2)
            tgt, thr_b3, thr_b2 = calibrated[sev]
            rng = np.random.default_rng([int(first) + i, c])
            batch = list(rng.choice(good, N_GOOD, replace=False)) + list(rng.choice(bad, N_BAD, replace=False))
            truth = np.array([False] * N_GOOD + [True] * N_BAD)
            feats = [raw(str(p), sev) for p in batch]
            plain = score(feats)
            aligned = score([b2.align(r, "mean", tgt, ref) for r in feats])
            for name, scores, thr in (
                ("Vanilla", plain, float(bank["threshold"])),
                ("B3", plain, thr_b3),
                ("B2 + B3", aligned, thr_b2),
            ):
                rows.append({"timestamp": ts, "batch": int(first) + i, "category": cat, "pipeline": name,
                             "severity": sev, "threshold": round(float(thr), 4), **metrics(scores > thr, truth)})
        print(f"[{cat}] ok", flush=True)

    df = pd.DataFrame(rows)
    if old is not None:
        df = pd.concat([old, df], ignore_index=True)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(f"{OUT} : {len(df)} lignes")


if __name__ == "__main__":
    main()
