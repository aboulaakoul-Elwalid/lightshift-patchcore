"""Figures (PNG) and Typst tables/numbers for the French deliverable report (report/typst/main.typ). All values come from results/."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
FIG = REPO / "report/typst/figures"
GEN = REPO / "report/typst/generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
BLUE, RED, TEAL, GRAY, AMB = "#1e3a8a", "#9d3f29", "#116a66", "#6b7280", "#b7791f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "axes.grid": True, "grid.alpha": .25})
fm = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
pc = lambda x, d=0: f"{100 * x:.{d}f} %".replace(".", ",")  # noqa: E731


def csv(p):
    p = R / p
    return pd.read_csv(p) if p.exists() else None


def q(s):  # typst string literal
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def table(name, cols, header, rows):
    body = ",\n".join("(" + ", ".join(q(c) for c in r) + ",)" for r in rows)
    return f"#let {name} = styled-table(({', '.join(cols)}), ({', '.join(q(h) for h in header)},), (\n{body},\n))\n"


G = json.loads((R / "grid/summary.json").read_text())
M, P, PC, CL, AB = G["main"], G["paired"], G["per_cat"], G["clean"], G["ablation"]
FR = {"vanilla, source threshold": "vanilla, seuil source", "B1 (equal-memory augmented bank), source threshold": "B1 (banque augmentée), seuil source",
      "B2-instance (no target data), source threshold": "B2-instance (sans photo cible), seuil source", "B3 only (vanilla scores)": "B3 seul",
      "B1 + B3": "B1 + B3", "B2a (mean) + B3": "B2a (moyenne) + B3", "B2b (mean+std) + B3": "B2b (moyenne + écart-type) + B3",
      "B2-instance + B3": "B2-instance + B3", "B2-CORAL (covariance) + B3": "B2-CORAL (covariance) + B3", "B1 + B2a + B3": "B1 + B2a + B3"}
tabs, nums = [], {}

# ---------------------------------------------------------------- tables
ci = lambda v: f"{fm(v[0])} [{fm(v[1])} ; {fm(v[2])}]"  # noqa: E731
dci = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f} ; {100 * v[2]:+.1f}]".replace(".", ",")  # noqa: E731
tabs.append(table("t-main", ["3.9cm", "3.2cm", "1.1cm", "1.5cm", "1.5cm", "1.1cm", "1.6cm"],
                  ["Méthode", "AUROC [IC 95 %]", "AP", "FPR", "TPR", "F1", "σ graines (FPR)"],
                  [[FR[k], ci(v["auroc"]), fm(v["ap"]), pc(v["fpr"][0], 1), pc(v["tpr"][0], 1), fm(v["f1"][0]), pc(v["seed_sd"]["fpr"], 1)] for k, v in M.items()]))
tabs.append(table("t-pair", ["5.2cm", "3.6cm", "3.6cm", "3.6cm"], ["Méthode contre « B3 seul » (points)", "Δ AUROC", "Δ TPR", "Δ FPR"],
                  [[FR[k], dci(v["auroc"]), dci(v["tpr"]), dci(v["fpr"])] for k, v in P.items() if not k.startswith("B3 only")]))
keys = ["B3 only (vanilla scores)", "B2a (mean) + B3", "B2b (mean+std) + B3", "B2-instance + B3", "B2-CORAL (covariance) + B3", "B1 + B3"]
tabs.append(table("t-cat", ["2.1cm"] + ["2.6cm"] * 6, ["Catégorie", "B3 seul", "B2a+B3", "B2b+B3", "instance+B3", "CORAL+B3", "B1+B3"],
                  [[c] + [f"{fm(PC[c][k]['auroc'])} / {pc(PC[c][k]['fpr'])} / {pc(PC[c][k]['tpr'])}" for k in keys] for c in PC]))


def abl(name, cfgs, lab):
    rows = []
    for cfg in cfgs:
        a, b, c = AB[name][f"{cfg}|none|src"], AB[name][f"{cfg}|none|b3"], AB[name][f"{cfg}|b2a|b3"]
        rows.append([lab[cfg], fm(a["auroc"][0]), pc(a["fpr"][0]), pc(b["fpr"][0]), pc(b["tpr"][0]), fm(c["auroc"][0]), pc(c["tpr"][0])])
    return rows


H = ["Configuration", "AUROC", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3"]
tabs.append(table("t-layers", ["3.5cm"] + ["2cm"] * 6, H, abl("layers", ["B0|l2|25", "B0|l3|25", "B0|both|25"],
                                                              {"B0|l2|25": "couche 2 seule", "B0|l3|25": "couche 3 seule", "B0|both|25": "couches 2 + 3"})))
tabs.append(table("t-coreset", ["3.5cm"] + ["2cm"] * 6, H, abl("coreset", ["B0|both|1", "B0|both|10", "B0|both|25", "B1|both|1", "B1|both|10", "B1|both|25"],
                                                              {"B0|both|1": "coreset 1 %", "B0|both|10": "coreset 10 %", "B0|both|25": "coreset 25 %",
                                                               "B1|both|1": "coreset 1 % + B1", "B1|both|10": "coreset 10 % + B1", "B1|both|25": "coreset 25 % + B1"})))

q6 = csv("qr6/qr6_natural_rows.csv")
rows = []
for cat, x in q6.groupby("cat"):
    kmax = int(x.k.max())
    x = x[x.cond != "regular"]
    n0, nk, ak = x[(x.variant == "none") & (x.k == 0)], x[(x.variant == "none") & (x.k == kmax)], x[(x.variant == "b2a") & (x.k == kmax)]
    rows.append([cat, str(kmax), fm(n0.auroc.mean(), 2), pc(n0.fpr_src.mean()), pc(nk.fpr_tgt.mean()), pc(nk.tpr_tgt.mean()), fm(ak.auroc.mean(), 2), pc(ak.fpr_tgt.mean()), pc(ak.tpr_tgt.mean())])
tabs.append(table("t-q6", ["2cm", "0.8cm"] + ["1.9cm"] * 7, ["Catégorie AD 2", "k", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "FPR B2a+B3", "TPR B2a+B3"], rows))

lim = csv("limits/rows.csv")
lim["kind"] = lim["shift"].str.split("-").str[0]
rows = []
for kind, lab in (("clean", "aucune"), ("blur", "flou gaussien"), ("perspective", "perspective"), ("rotation", "rotation")):
    x = lim[lim.kind == kind]
    n, a, c = (x[x.variant == v] for v in ("none", "b2a", "coral"))
    rows.append([lab, fm(n.auroc.mean()), pc(n.fpr_src.mean()), pc(n.fpr_b3.mean()), pc(n.tpr_b3.mean()), fm(a.auroc.mean()), pc(a.tpr_b3.mean()), fm(c.auroc.mean()), pc(c.fpr_b3.mean())])
tabs.append(table("t-lim", ["2.4cm"] + ["1.8cm"] * 8, ["Perturbation", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3", "AUROC CORAL", "FPR CORAL+B3"], rows))

pix = csv("pixel/rows.csv")
rows = []
for cond in ["clean"] + sorted(set(pix["shift"]) - {"clean"}):
    x = pix[pix["shift"] == cond]
    r = [cond]
    for v in ("none", "b2a", "b2inst"):
        y = x[x.variant == v]
        r += [fm(y.pixel_auroc.mean()), fm(y.aupro.mean())]
    rows.append(r)
tabs.append(table("t-pix", ["2.6cm"] + ["2.1cm"] * 6, ["Condition", "AUROC pixel vanilla", "AU-PRO vanilla", "AUROC pixel B2a", "AU-PRO B2a", "AUROC pixel instance", "AU-PRO instance"], rows))

rows = []
b4, rd, tt = csv("b4/rows.csv"), csv("rd/rows.csv"), csv("tta/rows.csv")
s = b4[b4["shift"] != "clean"]
for v, lab in (("none", "PaDiM (gaussienne par position), B3 seul"), ("b2a", "PaDiM + B2a + B3")):
    x = s[s.variant == v]
    rows.append([lab, fm(x.auroc.mean()), pc(x.fpr_src.mean()), pc(x.fpr_b3.mean()), pc(x.tpr_b3.mean())])
x = rd[rd["shift"] != "clean"]
rows.append(["Reverse Distillation (appris), B3 seul", fm(x.auroc.mean()), pc(x.fpr_src.mean()), pc(x.fpr_b3.mean()), pc(x.tpr_b3.mean())])
s = tt[tt["shift"] != "clean"]
for v, lab in (("none", "PatchCore, B3 seul (mêmes conditions)"), ("b2a", "PatchCore + B2a + B3 (mêmes conditions)"), ("tta", "adaptation affine au test, inspirée de RoDA (simplifiée) + B3")):
    x = s[s.variant == v]
    rows.append([lab, fm(x.auroc.mean()), pc(x.fpr_src.mean()), pc(x.fpr_b3.mean()), pc(x.tpr_b3.mean())])
tabs.append(table("t-models", ["7.2cm"] + ["2.3cm"] * 4, ["Modèle / méthode", "AUROC", "FPR seuil source", "FPR B3", "TPR B3"], rows))

ins = csv("insample/rows.csv")
rows = [[{"none": "aucun alignement", "b2a": "B2a", "b2b": "B2b", "coral": "CORAL"}[v], pc(x.fpr_insample.mean()), pc(x.fpr_heldout.mean()), fm(x.mean_score_fit.mean()), fm(x.mean_score_held.mean())]
        for v, x in ins.groupby("variant")]
tabs.append(table("t-ins", ["3cm"] + ["3.2cm"] * 4, ["Alignement", "FPR, seuil sur les 10 photos d'ajustement", "FPR, seuil sur 10 autres photos", "Score moyen, photos d'ajustement", "Score moyen, photos non vues"], rows))

for name, f, k in (("t-con10", "contamination/rows.csv", 10), ("t-con50", "contamination/rows_k50.csv", 50)):
    d = csv(f)
    rows = [[f"{m} sur {k}", fm(x.thr.mean(), 2), pc(x.fpr.mean(), 1), pc(x.tpr.mean())] for m, x in d[d.variant == "none"].groupby("m")]
    tabs.append(table(name, ["4.4cm"] + ["3cm"] * 3, ["Photos défectueuses parmi la calibration", "Seuil B3", "FPR", "TPR (défauts détectés)"], rows))

neg = csv("negctl/rows.csv")
neg = neg[neg.k == 10]
a = neg.groupby(["cat", "dtype", "shift", "variant"]).auroc.mean().unstack("variant")
t = neg.groupby(["cat", "dtype", "variant"]).tpr.mean().unstack("variant")
rows = []
for (c, ty), x in a.groupby(level=[0, 1]):
    rows.append([f"{c} / {ty}", fm(x.none.mean()), fm(x.b2a.mean()), fm(x.b2b.mean()), f"{100 * (x.b2a - x.none).min():+.1f}".replace(".", ","), f"{100 * (x.b2b - x.none).min():+.1f}".replace(".", ","),
                 pc(t.loc[(c, ty), "none"]), pc(t.loc[(c, ty), "b2a"])])
tabs.append(table("t-neg", ["3.6cm"] + ["1.8cm"] * 7, ["Catégorie / type de défaut", "AUROC vanilla", "AUROC B2a", "AUROC B2b", "pire écart B2a (pts)", "pire écart B2b (pts)", "TPR vanilla+B3", "TPR B2a+B3"], rows))

b5 = json.loads((R / "b5/rows.json").read_text())
rows = []
for c, v in b5.items():
    for k, x in v.items():
        size, crop = k.split("_")
        rows.append([c, size, "recadrage objet" if crop == "crop" else "image entière", pc(x["mean_crop_area"]), fm(x["auroc"])])
tabs.append(table("t-b5", ["2.5cm", "2.3cm", "3.5cm", "3.5cm", "2.5cm"], ["Catégorie", "Taille", "Prétraitement", "Surface conservée", "AUROC"], rows))

al = csv("drift_alarm/rows.csv").assign(harm=lambda d: d.fpr_src >= 0.3)
from sklearn.metrics import roc_auc_score  # noqa: E402

rows = []
for c, x in al.groupby("cat"):
    fa, fb = x.flag_A > .5, x.flag_B > .5
    rows.append([c, fm(x.null_mean.iloc[0]), f"{int(x.harm.sum())}/25", f"{int((fa & x.harm).sum())}/{int(x.harm.sum())}", f"{int((~fa & ~x.harm).sum())}/{int((~x.harm).sum())}",
                 f"{int((fb & x.harm).sum())}/{int(x.harm.sum())}", f"{int((~fb & ~x.harm).sum())}/{int((~x.harm).sum())}", fm(roc_auc_score(x.harm, x.z), 2)])
tabs.append(table("t-alarm", ["2cm"] + ["2.3cm"] * 7, ["Catégorie", "Moyenne du bruit nul", "Conditions nocives", "Règle A : nuisance détectée", "Règle A : inoffensif épargné", "Règle B : nuisance détectée", "Règle B : inoffensif épargné", "AUROC de la dérive"], rows))

b1f = csv("b1family/rows.csv")
if b1f is not None:
    m = b1f.groupby(["train_family", "test_family"]).fpr_src.mean().unstack("test_family")
    order = ["plain", "gamma", "brightness", "contrast", "color_temp", "shading"]
    cols = ["clean", "gamma", "brightness", "contrast", "color_temp", "shading"]
    tabs.append(table("t-b1fam", ["3cm"] + ["2.1cm"] * 6, ["Banque entraînée avec"] + [f"test : {c}" for c in cols], [[("banque simple" if r == "plain" else r)] + [pc(m.loc[r, c]) for c in cols] for r in order]))
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    arr = m.loc[order, cols].values
    im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(order)), ["banque simple" if r == "plain" else r for r in order])
    ax.grid(False)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{100 * arr[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if arr[i, j] > .55 else "black")
    ax.set_title("B1 une famille à la fois : fausses alarmes (%) au seuil source", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "b1family.png")
    plt.close(fig)
    nums["b1fam_diag"] = pc(np.mean([m.loc[f, f] for f in cols[1:]]))
    nums["b1fam_off"] = pc(np.mean([m.loc[r, c] for r in order[1:] for c in cols[1:] if r != c]))
    nums["b1fam_plain"] = pc(np.mean([m.loc["plain", c] for c in cols[1:]]))

_p = sorted((R / "b4adapter").glob("rows_*.csv"))
ad = pd.concat([pd.read_csv(f) for f in _p]) if len(_p) == 3 else None
if ad is not None:
    s = ad[ad["shift"] != "clean"]
    rows = []
    lab = {"none": "aucun adaptateur", "r64": "rang 64", "r256": "rang 256", "full": "rang plein (1 536)", "r256-deep": "rang 256, 2 couches"}
    for v in ["none", "r64", "r256", "full", "r256-deep"]:
        x = s[s.adapter == v]
        c = ad[(ad["shift"] == "clean") & (ad.adapter == v)]
        rows.append([lab[v], fm(c.auroc.mean()), fm(x.auroc.mean()), pc(x.fpr_src.mean()), pc(x.fpr_b3.mean()), pc(x.tpr_b3.mean())])
    tabs.append(table("t-adapter", ["3.8cm"] + ["2.4cm"] * 5, ["Adaptateur résiduel (B4)", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR B3", "TPR B3"], rows))


# ---- RD sensitivity, RoDA-BN, generality (optional files)
rdp = {e: R / f"rd/rows_e{e}.csv" for e in (30, 200)}
if all(f.exists() for f in rdp.values()):
    rows = []
    for e, d in ((30, pd.read_csv(rdp[30])), (100, rd), (200, pd.read_csv(rdp[200]))):
        c, x = d[d["shift"] == "clean"], d[d["shift"] != "clean"]
        sh = d[d["shift"] == "shading-s3"]
        rows.append([f"{e} époques", fm(c.auroc.mean()), fm(x.auroc.mean()), pc(x.fpr_src.mean()), pc(sh.fpr_src.mean()), pc(x.fpr_b3.mean()), pc(x.tpr_b3.mean())])
    tabs.append(table("t-rdsens", ["3cm"] + ["2.3cm"] * 6, ["Reverse Distillation", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR source (ombrage)", "FPR B3", "TPR B3"], rows))
rb = R / "roda/rows.csv"
if rb.exists():
    x = pd.read_csv(rb)
    x = x[x["shift"] != "clean"]
    s = tt[tt["shift"] != "clean"]
    rows = [[lab, fm(y.auroc.mean()), pc(y.fpr_src.mean()), pc(y.fpr_b3.mean()), pc(y.tpr_b3.mean())] for lab, y in
            (("PatchCore, B3 seul", s[s.variant == "none"]), ("PatchCore + B2a + B3", s[s.variant == "b2a"]),
             ("adaptation affine simplifiée + B3", s[s.variant == "tta"]), ("RoDA-BN : adaptation des BatchNorm + Sinkhorn + B3", x))]
    tabs.append(table("t-roda", ["7.2cm"] + ["2.3cm"] * 4, ["Méthode (mêmes conditions : 1 graine, sévérité 3, k = 10)", "AUROC", "FPR seuil source", "FPR B3", "TPR B3"], rows))
gp = sorted((R / "generality").glob("rows_*.csv"))
if gp:
    gd = pd.concat([pd.read_csv(f) for f in gp])
    rows = []
    for (dsn, cat), x in gd.groupby(["ds", "cat"]):
        c, sft = x[x["shift"] == "clean"], x[x["shift"] != "clean"]
        a = sft[sft.variant == "none"]
        rows.append([f"{dsn} / {cat}", fm(c[c.variant == "none"].auroc.mean(), 2), fm(a.auroc.mean(), 2), pc(a.fpr_src.mean()), pc(a.fpr_b3.mean()), pc(a.tpr_b3.mean()),
                     fm(sft[sft.variant == "b2a"].auroc.mean(), 2), pc(sft[sft.variant == "b2a"].tpr_b3.mean())])
    tabs.append(table("t-gen", ["3.6cm"] + ["1.8cm"] * 7, ["Jeu / catégorie", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3"], rows))
    if "auroc_logical" in gd:
        rows = []
        for cat, x in gd[gd.ds == "loco"].groupby("cat"):
            r = [cat]
            for lab in ("clean", "shift"):
                y = x[(x["shift"] == "clean")] if lab == "clean" else x[x["shift"] != "clean"]
                y = y[y.variant == "none"]
                r += [fm(y.auroc_logical.mean()), fm(y.auroc_structural.mean())]
            rows.append(r)
        tabs.append(table("t-loco", ["3cm"] + ["2.7cm"] * 4, ["Catégorie MVTec LOCO", "AUROC logique, propre", "AUROC structurel, propre", "AUROC logique, décalé", "AUROC structurel, décalé"], rows))
(GEN / "tables.typ").write_text("#import \"../ensa_style.typ\": *\n" + "\n".join(tabs), encoding="utf-8")

# ---------------------------------------------------------------- figures
v, b3, b2a, b2b, ins_, co = (M[k] for k in ("vanilla, source threshold", "B3 only (vanilla scores)", "B2a (mean) + B3", "B2b (mean+std) + B3", "B2-instance + B3", "B2-CORAL (covariance) + B3"))
fig, ax = plt.subplots(figsize=(6.4, 2.9))
items = [("vanilla\nseuil source", M["vanilla, source threshold"]["fpr"][0], RED), ("B1\nseuil source", M["B1 (equal-memory augmented bank), source threshold"]["fpr"][0], RED),
         ("instance\nseuil source", M["B2-instance (no target data), source threshold"]["fpr"][0], RED), ("B3\nseul", b3["fpr"][0], BLUE), ("B2a\n+ B3", b2a["fpr"][0], BLUE),
         ("B2b\n+ B3", b2b["fpr"][0], BLUE), ("instance\n+ B3", ins_["fpr"][0], BLUE), ("CORAL\n+ B3", co["fpr"][0], BLUE)]
ax.bar(range(len(items)), [i[1] * 100 for i in items], color=[i[2] for i in items])
for i, it in enumerate(items):
    ax.text(i, it[1] * 100 + 1.5, f"{it[1] * 100:.0f}", ha="center", fontsize=8)
ax.axhline(10, color=GRAY, ls="--", lw=1)
ax.text(len(items) - .5, 11.5, "cible α = 10 %", ha="right", fontsize=8, color=GRAY)
ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=7.5)
ax.set_ylabel("fausses alarmes (%)")
ax.set_ylim(0, 90)
fig.tight_layout()
fig.savefig(FIG / "fpr_methods.png")
plt.close(fig)

q4 = csv("qr4/qr4_rows.csv")
q4s = q4[q4["shift"] != "clean"]
ks = (5, 10, 25, 50)
th = [(k + 1 - min(k, math.ceil((k + 1) * .9))) / (k + 1) * 100 for k in ks]
fig, ax = plt.subplots(figsize=(5.4, 2.7))
ax.plot(ks, th, "--", color=GRAY, label="théorie (n+1−k)/(n+1)")
for vv, lab, col in (("none", "B3 seul", BLUE), ("b2a", "B2a + B3", TEAL), ("b2b", "B2b + B3", AMB)):
    ax.plot(ks, [q4s[(q4s.variant == vv) & (q4s.k == k)].fpr_tgt.mean() * 100 for k in ks], "o-", color=col, label=lab)
ax.set_xscale("log")
ax.set_xticks(ks, [str(k) for k in ks])
ax.set_xlabel("nombre k de photos normales du nouvel éclairage")
ax.set_ylabel("fausses alarmes (%)")
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "ncurve.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for ax, cat in zip(axs, ("vial", "sheet_metal")):
    x = q6[q6.cat == cat]
    kmax = int(x.k.max())
    conds = list(x[(x.variant == "none") & (x.k == 0)].cond)
    a0 = x[(x.variant == "none") & (x.k == 0)].set_index("cond")
    ak = x[(x.variant == "none") & (x.k == kmax)].set_index("cond")
    xs = np.arange(len(conds))
    ax.bar(xs - .2, [a0.loc[c, "fpr_src"] * 100 for c in conds], .4, color=RED, label="seuil source")
    ax.bar(xs + .2, [ak.loc[c, "fpr_tgt"] * 100 for c in conds], .4, color=BLUE, label=f"B3 (k = {kmax})")
    ax.set_xticks(xs, conds, rotation=40, ha="right", fontsize=7)
    ax.set_title(cat, fontsize=9)
axs[0].set_ylabel("fausses alarmes (%)")
axs[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "real_light.png")
plt.close(fig)

q1 = csv("qr1/qr1_rows.csv")
q1 = q1[q1.family != "clean"]
fig, ax = plt.subplots(figsize=(5.0, 2.8))
cm = {"bottle": BLUE, "hazelnut": TEAL, "leather": AMB}
for c, x in q1.groupby("cat"):
    ax.scatter(np.sqrt(x.drift_all), x.fpr_src * 100, s=12, color=cm[c], label=c, alpha=.8)
ax.set_xlabel("dérive des statistiques de canal (échelle racine carrée)")
ax.set_ylabel("fausses alarmes au seuil source (%)")
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "drift.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.4, 2.7))
kinds = ["clean", "blur", "perspective", "rotation"]
labs = ["aucune", "flou", "perspective", "rotation"]
w = .27
for i, (vv, lab, col) in enumerate((("none", "AUROC vanilla", BLUE), ("b2a", "AUROC B2a", TEAL))):
    ax.bar(np.arange(4) + (i - .5) * w * 1.1, [lim[(lim.kind == k) & (lim.variant == vv)].auroc.mean() for k in kinds], w, color=col, label=lab)
ax.bar(np.arange(4) + 1.1 * w, [lim[(lim.kind == k) & (lim.variant == "none")].tpr_b3.mean() for k in kinds], w, color=AMB, label="TPR de B3")
ax.set_xticks(range(4), labs)
ax.set_ylim(.4, 1.05)
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "limits.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 2.6))
c10, c50 = csv("contamination/rows.csv"), csv("contamination/rows_k50.csv")
for d, lab, col in ((c10, "k = 10", RED), (c50, "k = 50", BLUE)):
    g = d[d.variant == "none"].groupby("m").tpr.mean()
    ax.plot(g.index, g.values * 100, "o-", color=col, label=lab)
ax.set_xlabel("nombre de photos défectueuses parmi les k de calibration")
ax.set_ylabel("défauts détectés (%)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "contamination.png")
plt.close(fig)

if ad is not None:
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    s = ad[ad["shift"] != "clean"].groupby("adapter")[["fpr_src", "fpr_b3", "tpr_b3"]].mean()
    names = ["none", "r64", "r256", "full", "r256-deep"]
    xs = np.arange(len(names))
    ax.bar(xs - .2, [s.loc[n, "fpr_src"] * 100 for n in names], .4, color=RED, label="FPR seuil source")
    ax.bar(xs + .2, [s.loc[n, "fpr_b3"] * 100 for n in names], .4, color=BLUE, label="FPR B3")
    ax.set_xticks(xs, ["aucun", "rang 64", "rang 256", "plein", "rang 256\n2 couches"], fontsize=7.5)
    ax.set_ylabel("fausses alarmes (%)")
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "adapter.png")
    plt.close(fig)

# ---------------------------------------------------------------- numbers
qr5 = json.loads((R / "qr5/qr5.json").read_text())
nums.update({
    "van_auroc": fm(v["auroc"][0]), "van_fpr": pc(v["fpr"][0]), "van_f1": fm(v["f1"][0], 2), "b3_fpr": pc(b3["fpr"][0]), "b3_tpr": pc(b3["tpr"][0], 1),
    "b2a_dtpr": dci(P["B2a (mean) + B3"]["tpr"]), "b2a_dauroc": dci(P["B2a (mean) + B3"]["auroc"]), "b2a_dfpr": dci(P["B2a (mean) + B3"]["fpr"]),
    "inst_src": pc(M["B2-instance (no target data), source threshold"]["fpr"][0]), "b2b_fpr": pc(b2b["fpr"][0]), "coral_fpr": pc(co["fpr"][0]),
    "ins_coral": pc(ins[ins.variant == "coral"].fpr_insample.mean()), "ins_coral_h": pc(ins[ins.variant == "coral"].fpr_heldout.mean()),
    "ins_b2b": pc(ins[ins.variant == "b2b"].fpr_insample.mean()), "ins_b2b_h": pc(ins[ins.variant == "b2b"].fpr_heldout.mean()),
    "qr5_cpu": fm(qr5["cpu"]["p95_ratio"], 2), "qr5_gpu": fm(qr5["cuda"]["p95_ratio"], 2), "cal_gpu": fm(qr5["cuda"]["calibration"]["k=10_total_s"], 1),
    "seed_sd_fpr": pc(v["seed_sd"]["fpr"], 1), "b1_src": pc(M["B1 (equal-memory augmented bank), source threshold"]["fpr"][0]),
})
(GEN / "numbers.typ").write_text("#let N = (\n" + ",\n".join(f"  {k}: {q(val)}" for k, val in nums.items()) + ",\n)\n", encoding="utf-8")
print("assets ok:", len(tabs), "tables;", len(list(FIG.glob('*.png'))), "figures")
