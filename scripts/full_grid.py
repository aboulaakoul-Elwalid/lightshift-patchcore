"""Full experiment grid (sujet 4.3-4.5): all methods, 3 seeds, scores stored for bootstrap CIs.

Per seed s in {0,1,2} and category: split train/good 60% bank / 10% source calibration / 30% target pool (seed s),
coreset seed s, shift seed s. Conditions: clean + 5 families x severities {2,3,4}.
MAIN configuration (layers 2+3, coreset 25%):
  banks   B0 (plain) and B1 (equal-memory augmented bank, all 5 families)
  B2 variants a (mean), b (mean+std), inst (per-image, no target data), coral (covariance, shrink 0.1); k=10 target photos, 5 draws
  thresholds: src (clean calibration), b3 (conformal on the k aligned target photos, alpha=0.1)
ABLATIONS (conditions clean + 5 families at severity 3, variants none / b2a): layers {l2,l3} (B0, 25%) and coreset {1,10}% x {B0,B1} (both layers); main config = both layers, 25%
Outputs results/grid/scores.pkl  (key -> dict(sg, sb, thr_src, thr_b3)) and results/grid/meta.json
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr4_ncurve as q  # noqa: E402
from lightshift import b2  # noqa: E402
from lightshift.b3 import conformal_threshold  # noqa: E402
from lightshift.patchcore import Extractor, build_bank, image_scores  # noqa: E402
from lightshift.shift import SHIFT_FAMILIES, shifted_pil  # noqa: E402

OUT = q.REPO / "results" / "grid"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA, K, DRAWS = 0.1, 10, 5
SEEDS = (0, 1, 2)
SEVS = (2, 3, 4)
LAYERS = {"both": slice(0, 1536), "l2": slice(0, 512), "l3": slice(512, 1536)}
FRACS = (0.01, 0.10, 0.25)


def split(cat, seed):
    files = sorted((q.MVT / cat / "train" / "good").glob("*.png"))
    idx = np.random.default_rng(seed).permutation(len(files))
    b, c = int(0.6 * len(files)), int(0.7 * len(files))
    pick = lambda ii: [files[i] for i in ii]  # noqa: E731
    good = sorted((q.MVT / cat / "test" / "good").glob("*.png"))
    bad = sorted(p for p in (q.MVT / cat / "test").glob("*/*.png") if p.parent.name != "good")
    return pick(idx[:b]), pick(idx[b:c]), pick(idx[c:]), good, bad


def feats(ext, paths, fam, sev, seed):
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if fam is not None:
            img = shifted_pil(img, fam, sev, rng_seed=seed)
        out.append(ext.raw(img))
    return torch.stack(out)


def aug_bank_raw(ext, bank_f, seed):
    rng = np.random.default_rng(seed + 7)
    out = []
    for p in bank_f:
        img = Image.open(p).convert("RGB")
        if rng.random() > 1.0 / 6:  # ~1/(F+1) of the images stay clean
            img = shifted_pil(img, SHIFT_FAMILIES[rng.integers(5)], int(rng.integers(1, 5)), rng_seed=seed)
        out.append(ext.raw(img))
    return torch.stack(out)


def run(cat, seed, ext, store):
    t0 = time.time()
    bank_f, cal_f, pool_f, good_f, bad_f = split(cat, seed)
    braw = feats(ext, bank_f, None, 0, seed)
    ref = b2.pool([b2.image_moments(x) for x in braw])
    ref_cov = b2.cov_moments(list(braw), shrink=0.1)
    cr_half = b2._sym_pow(ref_cov.cov, 0.5).float()
    graw = aug_bank_raw(ext, bank_f, seed)
    cal = feats(ext, cal_f, None, 0, seed)
    banks = {}  # (aug, layers, frac) -> bank

    def get_bank(aug, ly, fr):
        key = (aug, ly, fr)
        if key not in banks:
            raw = graw if aug else braw
            banks[key] = build_bank(list(raw[:, :, LAYERS[ly]]), fr, seed)
        return banks[key]

    thr_cache = {}

    def thr_src(aug, ly, fr, mode="none"):
        key = (aug, ly, fr, mode)
        if key not in thr_cache:
            x = cal if mode == "none" else b2.align(cal, mode, None, ref)
            thr_cache[key] = conformal_threshold(image_scores(x[:, :, LAYERS[ly]], get_bank(aug, ly, fr)), ALPHA)
        return thr_cache[key]

    get_bank(False, "both", 0.25)
    get_bank(True, "both", 0.25)
    pool_clean = feats(ext, pool_f, None, 0, seed)
    clean_mom = None
    conds = [("clean", 0)] + [(f, s) for f in SHIFT_FAMILIES for s in SEVS]
    for fam, sev in conds:
        key_c = "clean" if fam == "clean" else f"{fam}-s{sev}"
        sh = None if fam == "clean" else fam
        tg, tb = feats(ext, good_f, sh, sev, seed), feats(ext, bad_f, sh, sev, seed)
        pl = pool_clean if sh is None else feats(ext, pool_f, sh, sev, seed)
        pm = [b2.image_moments(x) for x in pl]
        abl = fam == "clean" or sev == 3

        def emit(variant, cfg, draw, sg, sb, ts, tt):
            store[(seed, cat, key_c, variant, cfg, draw)] = {"sg": sg.astype(np.float32), "sb": sb.astype(np.float32),
                                                             "thr_src": ts, "thr_b3": tt}

        configs = [(False, "both", 0.25)] + [(True, "both", 0.25)]
        if abl:
            # layer ablation (B0, 25%) and coreset-size ablation (B0 and B1, both layers, 1% / 10%)
            configs += [(False, "l2", 0.25), (False, "l3", 0.25)] + [(a, "both", fr) for a in (False, True) for fr in (0.01, 0.10)]
        for cfg in configs:
            aug, ly, fr = cfg
            main = cfg in ((False, "both", 0.25), (True, "both", 0.25))
            bank, sl = get_bank(*cfg), LAYERS[ly]
            cname = f"{'B1' if aug else 'B0'}|{ly}|{int(fr * 100)}"
            sc = lambda x: image_scores(x[:, :, sl], bank)  # noqa: E731
            sg0, sb0 = sc(tg), sc(tb)
            ts = thr_src(*cfg)
            pl0 = sc(pl)
            for d in range(DRAWS):
                idx = np.random.default_rng(1000 * K + d + 17 * seed).permutation(len(pool_f))[:K]
                tm = b2.pool([pm[i] for i in idx])
                emit("none", cname, d, sg0, sb0, ts, conformal_threshold(pl0[idx], ALPHA))
                al = lambda x, t=tm: b2.align(x, "mean", t, ref)  # noqa: E731
                emit("b2a", cname, d, sc(al(tg)), sc(al(tb)), ts, conformal_threshold(sc(al(pl[idx])), ALPHA))
                if not main:
                    continue
                al = lambda x, t=tm: b2.align(x, "meanstd", t, ref)  # noqa: E731
                emit("b2b", cname, d, sc(al(tg)), sc(al(tb)), ts, conformal_threshold(sc(al(pl[idx])), ALPHA))
                if not aug:
                    ti = thr_src(*cfg, mode="instance")
                    ai = lambda x: b2.align(x, "instance", None, ref)  # noqa: E731
                    emit("b2inst", cname, d, sc(ai(tg)), sc(ai(tb)), ti, conformal_threshold(sc(ai(pl[idx])), ALPHA))
                    ct = b2.cov_moments([pl[i] for i in idx], shrink=0.1)
                    T = (b2._sym_pow(ct.cov, -0.5).float() @ cr_half)
                    ac = lambda x, c=ct, T=T: (x - c.mean) @ T + ref.mean  # noqa: E731
                    emit("coral", cname, d, sc(ac(tg)), sc(ac(tb)), ts, conformal_threshold(sc(ac(pl[idx])), ALPHA))
        print(f"[{cat} s{seed}] {key_c} done ({time.time() - t0:.0f}s)", flush=True)
        del tg, tb, pl


if __name__ == "__main__":
    cats = [a for a in sys.argv[1:] if not a.startswith("s=")] or ["bottle", "hazelnut", "leather"]
    seeds = [int(a[2:]) for a in sys.argv[1:] if a.startswith("s=")] or SEEDS
    ext = Extractor()
    for seed in seeds:
        for cat in cats:
            store = {}
            run(cat, seed, ext, store)
            with (OUT / f"scores_{cat}_s{seed}.pkl").open("wb") as f:
                pickle.dump(store, f)
    (OUT / "meta.json").write_text(json.dumps({"alpha": ALPHA, "k": K, "draws": DRAWS, "seeds": list(seeds), "sevs": list(SEVS)}))
    print("done")
