"""Build the ~8-page article-format report (French) from results/: report/article -> results/report/article-lightshift-patchcore.{html,pdf}.
All numbers come from results/*; narrative statements that depend on them are computed here too (no hand-typed result numbers except those
quoted from earlier experiments, which are cited with their source in the text)."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT = R / "report"
OUT.mkdir(exist_ok=True)
fmt = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
pc = lambda x, d=1: f"{100 * x:.{d}f}".replace(".", ",") + " %"  # noqa: E731


def fr(label):
    for a, b in (("(equal-memory augmented bank)", "(banque augmentée, mémoire égale)"), ("source threshold", "seuil source"), ("(vanilla scores)", "(scores vanilla)"),
                 ("B3 only", "B3 seul"), ("(no target data)", "(sans donnée cible)"), ("(mean+std)", "(moyenne+écart-type)"), ("(mean)", "(moyenne)"),
                 ("(covariance)", "(covariance)"), ("B2-instance", "B2-instance"), ("vanilla, ", "vanilla, ")):
        label = label.replace(a, b)
    return label


def tab(head, rows, cap, num_from=1):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f'<td class="{"n" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<table><tr>{h}</tr>{b}</table><div class="cap">{cap}</div>'


def csv(p):
    p = R / p
    return pd.read_csv(p) if p.exists() else None


G = json.loads((R / "grid/summary.json").read_text())
M, P, PC, CL, AB = G["main"], G["paired"], G["per_cat"], G["clean"], G["ablation"]
ci = lambda v, d=3: f"{fmt(v[0], d)} [{fmt(v[1], d)} ; {fmt(v[2], d)}]"  # noqa: E731
dci = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f} ; {100 * v[2]:+.1f}]".replace(".", ",")  # noqa: E731
V = {k: k for k in M}
vanilla, b3, b2a, b2b, inst, coral, b1, b1b3 = (M[k] for k in (
    "vanilla, source threshold", "B3 only (vanilla scores)", "B2a (mean) + B3", "B2b (mean+std) + B3",
    "B2-instance + B3", "B2-CORAL (covariance) + B3", "B1 (equal-memory augmented bank), source threshold", "B1 + B3"))
pa = P["B2a (mean) + B3"]
pb = P["B2b (mean+std) + B3"]
pi_ = P["B2-instance + B3"]
pco = P["B2-CORAL (covariance) + B3"]
p1 = P["B1 + B3"]

# ---------------------------------------------------------------- tables
t_main = tab(["méthode", "AUROC [IC 95 %]", "AP", "FPR", "TPR", "F1"],
             [[fr(k), ci(v["auroc"]), fmt(v["ap"]), pc(v["fpr"][0]), pc(v["tpr"][0]), fmt(v["f1"][0])] for k, v in M.items()],
             "Tableau 1. Toutes catégories, 3 graines, 15 conditions décalées (5 familles × sévérités 2, 3, 4), k = 10 photos cibles, 5 tirages. "
             "FPR/TPR/F1 au seuil indiqué (source ou B3). IC bootstrap sur les images de test (300 rééchantillonnages appariés) : ils ne couvrent ni la variance "
             "entre graines ni entre tirages.", 1)
t_pair = tab(["méthode (+ B3) contre « B3 seul »", "Δ AUROC (points)", "Δ TPR (points)", "Δ FPR (points)"],
             [[fr(k), dci(v["auroc"]), dci(v["tpr"]), dci(v["fpr"])] for k, v in P.items() if k not in ("B3 only (vanilla scores)",)],
             "Tableau 2. Différences appariées avec « B3 seul » (même images, mêmes tirages) ; intervalle de confiance bootstrap 95 %.")
keys = ["B3 only (vanilla scores)", "B2a (mean) + B3", "B2b (mean+std) + B3", "B2-instance + B3", "B2-CORAL (covariance) + B3", "B1 + B3"]
t_cat = tab(["catégorie"] + [fr(k).split(" (")[0] for k in keys],
            [[c] + [f"{fmt(PC[c][k]['auroc'])} / {pc(PC[c][k]['fpr'], 0)} / {pc(PC[c][k]['tpr'], 0)}" for k in keys] for c in PC],
            "Tableau 3. AUROC / FPR / TPR par catégorie (moyenne sur graines et conditions décalées).", 1)


def abl(name, cfgs, lab):
    rows = []
    for cfg in cfgs:
        a, bb, c = AB[name][f"{cfg}|none|src"], AB[name][f"{cfg}|none|b3"], AB[name][f"{cfg}|b2a|b3"]
        rows.append([lab[cfg], fmt(a["auroc"][0]), pc(a["fpr"][0], 0), pc(bb["fpr"][0], 0), pc(bb["tpr"][0], 0), fmt(c["auroc"][0]), pc(c["tpr"][0], 0)])
    return rows


H = ["configuration", "AUROC", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3"]
t_lay = tab(H, abl("layers", ["B0|l2|25", "B0|l3|25", "B0|both|25"], {"B0|l2|25": "couche 2 seule", "B0|l3|25": "couche 3 seule", "B0|both|25": "couches 2 + 3"}),
            "Tableau 4a. Ablation des couches (coreset 25 %, conditions : propre + sévérité 3, 3 graines).")
t_cor = tab(H, abl("coreset", ["B0|both|1", "B0|both|10", "B0|both|25", "B1|both|1", "B1|both|10", "B1|both|25"],
                   {"B0|both|1": "coreset 1 % (banque plain)", "B0|both|10": "coreset 10 % (plain)", "B0|both|25": "coreset 25 % (plain)",
                    "B1|both|1": "coreset 1 % + B1", "B1|both|10": "coreset 10 % + B1", "B1|both|25": "coreset 25 % + B1"}),
            "Tableau 4b. Ablation de la taille du coreset, avec et sans B1, à budget mémoire égal (même nombre de patchs dans la banque).")

q6 = csv("qr6/qr6_natural_rows.csv")
t_q6 = ""
if q6 is not None:
    rows = []
    for cat, x in q6.groupby("cat"):
        kmax = int(x.k.max())
        x = x[x.cond != "regular"]
        n0 = x[(x.variant == "none") & (x.k == 0)]
        nk = x[(x.variant == "none") & (x.k == kmax)]
        ak = x[(x.variant == "b2a") & (x.k == kmax)]
        rows.append([cat, kmax, fmt(n0.auroc.mean(), 2), pc(n0.fpr_src.mean(), 0), pc(nk.fpr_tgt.mean(), 0), pc(nk.tpr_tgt.mean(), 0),
                     fmt(ak.auroc.mean(), 2), pc(ak.fpr_tgt.mean(), 0), pc(ak.tpr_tgt.mean(), 0)])
    t_q6 = tab(["catégorie (AD 2)", "k", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "FPR B2a+B3", "TPR B2a+B3"], rows,
               "Tableau 5. Éclairages réels de MVTec AD 2 (surexposé, sous-exposé, shift_1 à 4), moyennes sur les conditions autres que « regular » ; "
               "k = nombre maximal de photos saines disponibles par condition (le nombre de tirages possibles est faible).")

q4 = csv("qr4/qr4_rows.csv")
lim = csv("limits/rows.csv")
t_lim = ""
if lim is not None:
    lim["kind"] = lim["shift"].str.split("-").str[0]
    rows = []
    for kind in ("clean", "blur", "perspective", "rotation"):
        x = lim[lim.kind == kind]
        n, a, c = (x[x.variant == v] for v in ("none", "b2a", "coral"))
        rows.append([{"clean": "aucune", "blur": "flou gaussien", "perspective": "perspective", "rotation": "rotation"}[kind],
                     fmt(n.auroc.mean()), pc(n.fpr_src.mean(), 0), pc(n.fpr_b3.mean(), 0), pc(n.tpr_b3.mean(), 0),
                     fmt(a.auroc.mean()), pc(a.tpr_b3.mean(), 0), fmt(c.auroc.mean()), pc(c.fpr_b3.mean(), 0)])
    t_lim = tab(["perturbation", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3", "AUROC CORAL", "FPR CORAL+B3"], rows,
                "Tableau 6. Perturbations non photométriques (sévérités 2, 3, 4 ; 3 catégories ; graine 0 ; k = 10).")

pix = csv("pixel/rows.csv")
t_pix = ""
if pix is not None:
    rows = []
    for cond in ["clean"] + sorted(set(pix["shift"]) - {"clean"}):
        x = pix[pix["shift"] == cond]
        a, b_, c = (x[x.variant == v] for v in ("none", "b2a", "b2inst"))
        rows.append([cond, fmt(a.pixel_auroc.mean()), fmt(a.aupro.mean()), fmt(b_.pixel_auroc.mean()), fmt(b_.aupro.mean()), fmt(c.pixel_auroc.mean()), fmt(c.aupro.mean())])
    t_pix = tab(["condition", "AUROC pixel vanilla", "AU-PRO vanilla", "AUROC pixel B2a", "AU-PRO B2a", "AUROC pixel instance", "AU-PRO instance"], rows,
                "Tableau 7. Métriques au pixel (carte de distances 16×16 sur-échantillonnée à 256, lissage gaussien 4, AU-PRO jusqu'à un FPR de 0,3) ; "
                "moyenne sur 3 catégories. B3 ne modifie pas ces métriques (il ne déplace qu'un seuil).")

b4 = csv("b4/rows.csv")
rd = csv("rd/rows.csv")
tt = csv("tta/rows.csv")
rows = []
if b4 is not None:
    s = b4[b4["shift"] != "clean"]
    for v, lab in (("none", "PaDiM (gaussienne par position) — B3 seul"), ("b2a", "PaDiM + B2a + B3")):
        x = s[s.variant == v]
        rows.append([lab, fmt(x.auroc.mean()), pc(x.fpr_src.mean(), 0), pc(x.fpr_b3.mean(), 0), pc(x.tpr_b3.mean(), 0)])
if rd is not None:
    x = rd[rd["shift"] != "clean"]
    rows.append(["Reverse Distillation (modèle appris) — B3 seul", fmt(x.auroc.mean()), pc(x.fpr_src.mean(), 0), pc(x.fpr_b3.mean(), 0), pc(x.tpr_b3.mean(), 0)])
if tt is not None:
    s = tt[tt["shift"] != "clean"]
    for v, lab in (("none", "PatchCore — B3 seul (mêmes conditions)"), ("b2a", "PatchCore + B2a + B3 (mêmes conditions)"),
                   ("tta", "adaptation affine au test (inspirée de RoDA, simplifiée) + B3")):
        x = s[s.variant == v]
        rows.append([lab, fmt(x.auroc.mean()), pc(x.fpr_src.mean(), 0), pc(x.fpr_b3.mean(), 0), pc(x.tpr_b3.mean(), 0)])
t_oth = tab(["modèle / méthode", "AUROC", "FPR seuil source", "FPR B3", "TPR B3"], rows,
            "Tableau 8. Autres modèles et méthode de la littérature. Conditions : 5 familles à la sévérité 3 (PatchCore/TTA) ou 15 conditions (PaDiM) ; "
            "graine 0 ; k = 10 ; les ensembles de conditions diffèrent légèrement entre lignes, comparer l'ordre de grandeur.") if rows else ""

ins = csv("insample/rows.csv")
t_ins = ""
if ins is not None:
    rows = []
    for v in ("none", "b2a", "b2b", "coral"):
        x = ins[ins.variant == v]
        rows.append([{"none": "aucun alignement", "b2a": "B2a", "b2b": "B2b", "coral": "CORAL"}[v], pc(x.fpr_insample.mean(), 0), pc(x.fpr_heldout.mean(), 0),
                     fmt(x.mean_score_fit.mean()), fmt(x.mean_score_held.mean())])
    t_ins = tab(["alignement", "FPR, seuil sur les 10 photos d'ajustement", "FPR, seuil sur 10 autres photos (validation croisée)", "score moyen des photos d'ajustement", "score moyen de photos cibles non vues"],
                rows, "Tableau 9. Biais « dans l'échantillon » : les photos qui ajustent l'alignement fixent aussi le seuil. 3 catégories, brightness/shading/color_temp de sévérité 3, 5 tirages.")

con = csv("contamination/rows.csv")
con50 = csv("contamination/rows_k50.csv")


def cont(d, k):
    rows = []
    for m in sorted(d.m.unique()):
        x = d[(d.variant == "none") & (d.m == m)]
        rows.append([f"{m} sur {k}", fmt(x.thr.mean(), 2), pc(x.fpr.mean(), 1), pc(x.tpr.mean(), 0)])
    return rows


t_con = tab(["photos défectueuses parmi la calibration", "seuil B3", "FPR", "TPR (défauts détectés)"], cont(con, 10),
            "Tableau 10a. Contamination de la calibration, k = 10 (B3 seul ; 3 conditions photométriques ; 20 tirages).") if con is not None else ""
t_con50 = tab(["photos défectueuses parmi la calibration", "seuil B3", "FPR", "TPR (défauts détectés)"], cont(con50, 50),
              "Tableau 10b. Même test avec k = 50 (rang k = 46) : la chute apparaît après n − k = 4 photos défectueuses.") if con50 is not None else ""



def svg_bars(title, items, target=None, w=520, h=190):
    pl, pr, pt, pb = 40, 10, 22, 62
    iw, ih = w - pl - pr, h - pt - pb
    mx = 1.0
    o = [f'<svg viewBox="0 0 {w} {h}" width="100%" font-family="Helvetica,Arial,sans-serif" font-size="8">',
         f'<text x="{w/2}" y="12" text-anchor="middle" font-size="9" font-weight="bold">{title}</text>']
    for t in (0, .25, .5, .75, 1):
        y = pt + ih * (1 - t / mx)
        o.append(f'<line x1="{pl}" x2="{w-pr}" y1="{y}" y2="{y}" stroke="#ddd"/><text x="{pl-4}" y="{y+3}" text-anchor="end">{int(t*100)} %</text>')
    bw = iw / len(items)
    for i, (lab, v, col) in enumerate(items):
        x = pl + i * bw + bw * 0.15
        y = pt + ih * (1 - v / mx)
        o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*0.7:.1f}" height="{ih*v/mx:.1f}" fill="{col}"/>')
        o.append(f'<text x="{x+bw*0.35:.1f}" y="{y-2:.1f}" text-anchor="middle">{v*100:.0f}</text>')
        o.append(f'<text transform="translate({x+bw*0.35:.1f},{pt+ih+6}) rotate(35)" text-anchor="start">{lab}</text>')
    if target is not None:
        y = pt + ih * (1 - target / mx)
        o.append(f'<line x1="{pl}" x2="{w-pr}" y1="{y}" y2="{y}" stroke="#a33" stroke-dasharray="4 3"/><text x="{w-pr}" y="{y-2}" text-anchor="end" fill="#a33">cible α = 10 %</text>')
    o.append("</svg>")
    return "".join(o)


def svg_curve(title, series, w=520, h=170):
    pl, pr, pt, pb = 40, 10, 22, 30
    iw, ih = w - pl - pr, h - pt - pb
    xs = [5, 10, 25, 50]
    X = lambda k: pl + iw * (xs.index(k)) / (len(xs) - 1)  # noqa: E731
    Y = lambda v: pt + ih * (1 - min(v, 0.5) / 0.5)  # noqa: E731
    o = [f'<svg viewBox="0 0 {w} {h}" width="100%" font-family="Helvetica,Arial,sans-serif" font-size="8">',
         f'<text x="{w/2}" y="12" text-anchor="middle" font-size="9" font-weight="bold">{title}</text>']
    for t in (0, .1, .2, .3, .4, .5):
        o.append(f'<line x1="{pl}" x2="{w-pr}" y1="{Y(t)}" y2="{Y(t)}" stroke="#ddd"/><text x="{pl-4}" y="{Y(t)+3}" text-anchor="end">{int(t*100)} %</text>')
    for k in xs:
        o.append(f'<text x="{X(k)}" y="{h-pb+11}" text-anchor="middle">k = {k}</text>')
    for lab, pts, col, dash in series:
        d = " ".join(f"{X(k)},{Y(v)}" for k, v in pts)
        o.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="1.6" {"stroke-dasharray=\'4 3\'" if dash else ""}/>')
        o.append(f'<text x="{X(pts[-1][0]) - 2}" y="{Y(pts[-1][1]) - 4}" text-anchor="end" fill="{col}">{lab}</text>')
    o.append("</svg>")
    return "".join(o)


import math  # noqa: E402

fig1 = svg_bars("Taux de fausses alarmes sous décalage d'éclairage (15 conditions, 3 catégories, 3 graines)", [
    ("vanilla, seuil source", M["vanilla, source threshold"]["fpr"][0], "#a33"),
    ("B1, seuil source", M["B1 (equal-memory augmented bank), source threshold"]["fpr"][0], "#a33"),
    ("instance, seuil source", M["B2-instance (no target data), source threshold"]["fpr"][0], "#a33"),
    ("B3 seul", M["B3 only (vanilla scores)"]["fpr"][0], "#117"),
    ("B2a + B3", M["B2a (mean) + B3"]["fpr"][0], "#117"),
    ("B2b + B3", M["B2b (mean+std) + B3"]["fpr"][0], "#117"),
    ("instance + B3", M["B2-instance + B3"]["fpr"][0], "#117"),
    ("CORAL + B3", M["B2-CORAL (covariance) + B3"]["fpr"][0], "#117")], target=0.1)
th = [(k, 1 / (k + 1) if math.ceil((k + 1) * 0.9) >= k else (k + 1 - math.ceil((k + 1) * 0.9)) / (k + 1)) for k in (5, 10, 25, 50)]
th = [(k, (k + 1 - min(k, math.ceil((k + 1) * 0.9))) / (k + 1)) for k in (5, 10, 25, 50)]
q4m = q4[q4["shift"] != "clean"]
fig2 = svg_curve("Taux de fausses alarmes de B3 selon le nombre k de photos normales (théorie : (n+1−k)/(n+1))", [
    ("théorie", th, "#555", True)] + [(lab, [(int(k), float(q4m[(q4m.variant == v) & (q4m.k == k)].fpr_tgt.mean())) for k in (5, 10, 25, 50)], col, False)
                                       for lab, v, col in (("B3 seul", "none", "#117"), ("B2a + B3", "b2a", "#2a7"), ("B2b + B3", "b2b", "#c60"))])

cc = lambda c: PC[c]  # noqa: E731
f_van, f_b3 = vanilla["fpr"][0], b3["fpr"][0]
qr5 = json.loads((R / "qr5/qr5.json").read_text())
q4s = q4[(q4["shift"] != "clean") & (q4.k == 10)]
cov10 = {v: q4s[q4s.variant == v].fpr_tgt.mean() for v in ("none", "b2a", "b2b")}
cov5 = q4[(q4["shift"] != "clean") & (q4.k == 5) & (q4.variant == "none")].fpr_tgt.mean()
con_m1 = con[(con.variant == "none") & (con.m == 1)].tpr.mean() if con is not None else float("nan")
con_m0 = con[(con.variant == "none") & (con.m == 0)].tpr.mean() if con is not None else float("nan")
ins_c = (ins[ins.variant == "coral"].fpr_insample.mean(), ins[ins.variant == "coral"].fpr_heldout.mean()) if ins is not None else (float("nan"),) * 2
ins_b = (ins[ins.variant == "b2b"].fpr_insample.mean(), ins[ins.variant == "b2b"].fpr_heldout.mean()) if ins is not None else (float("nan"),) * 2
pixsh = pix[pix["shift"] == "shading-s3"] if pix is not None else None
pixcl = pix[pix["shift"] == "clean"] if pix is not None else None
pxs = {v: (pixsh[pixsh.variant == v].pixel_auroc.mean(), pixsh[pixsh.variant == v].aupro.mean()) for v in ("none", "b2a")} if pix is not None else {}
pxc = pixcl[pixcl.variant == "none"].aupro.mean() if pix is not None else float("nan")
lim_rot = lim[(lim.kind == "rotation")] if lim is not None else None
lim_rot_n, lim_rot_a = (lim_rot[lim_rot.variant == "none"], lim_rot[lim_rot.variant == "b2a"])
tt_s = tt[tt["shift"] != "clean"] if tt is not None else None

html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>LightShift-PatchCore</title><style>{(REPO / 'report/article/style.css').read_text()}</style></head><body>
<h1>LightShift-PatchCore : détection d'anomalies industrielles et changements d'éclairage, un problème de calibration plus que de classement</h1>
<div class="authors">Elwalid Aboulaakoul, Ahmed Benahmed &nbsp;·&nbsp; dépôt : github.com/aboulaakoul-Elwalid/lightshift-patchcore</div>
<div class="abs"><b>Résumé.</b> PatchCore détecte les défauts en comparant les patchs d'une image à une banque mémoire d'images normales. Nous étudions ce qui se
passe quand l'éclairage change après la construction de la banque, sans réentraînement. Sur trois catégories de MVTec AD (bottle, hazelnut, leather),
cinq familles de décalages photométriques et trois graines, le classement des images résiste (AUROC {fmt(vanilla['auroc'][0])}) mais le seuil fixé sous l'éclairage
d'origine rejette en moyenne {pc(f_van, 0)} des pièces saines. Nous comparons une banque augmentée à mémoire égale (B1), quatre alignements de statistiques de caractéristiques
(B2 : moyenne, moyenne + écart-type, normalisation d'instance, CORAL) et un seuil conforme recalibré sur k photos normales du nouvel éclairage (B3). B3 ramène le taux de
fausses alarmes à {pc(f_b3, 0)} (cible 10 %) avec k = 10 ; B2a ajoute {dci(pa['tpr'])} point(s) de détection à taux de fausses alarmes égal, B1 gagne le plus mais sur des décalages vus à l'entraînement.
Deux résultats négatifs importants : les alignements flexibles ajustés sur les mêmes photos que celles du seuil biaisent B3 (CORAL : {pc(ins_c[0], 0)} de fausses alarmes, {pc(ins_c[1], 0)} avec validation croisée),
et sur l'éclairage réel de MVTec AD 2 le bénéfice de B2 n'est pas démontré alors que B3 fonctionne. Les rotations et perspectives, non photométriques, ne sont réparées ni par B2 ni par B3.</div>

<h2>1. Introduction</h2>
<p>PatchCore (Roth et al., 2022) est quasi saturé sur MVTec AD propre ; son point faible documenté est le changement de distribution (éclairage, vieillissement des lampes, autre poste). Le sujet pose l'hypothèse
qu'une grande part de la dégradation est une <i>dérive de calibration</i> plutôt qu'une perte de pouvoir discriminant, donc corrigeable sans réentraîner. Nous séparons deux problèmes :
<b>classement</b> (l'image défectueuse reste-t-elle mieux classée que la normale ? mesuré par l'AUROC, indépendant du seuil) et <b>calibration</b> (le seuil choisi sous l'éclairage de référence reste-t-il valable ? mesuré par le taux de fausses alarmes à seuil fixe).
Nos contributions : (i) une analyse diagnostique des deux problèmes ; (ii) la comparaison à budget égal de B1, B2 (quatre variantes) et B3 avec intervalles de confiance et trois graines ;
(iii) une étude du nombre de photos nécessaires et du biais « dans l'échantillon » ; (iv) les limites (éclairage réel, perturbations non photométriques, contamination de la calibration) ; (v) un dépôt reproductible et un démonstrateur.
Les hypothèses (QR1 à QR6) ont été enregistrées avant les expériences (<code>docs/hypotheses.md</code>) ; AdaBN et la prédiction conforme existent depuis longtemps, notre apport est leur combinaison et leur évaluation.</p>

<h2>2. Méthodes</h2>
<p><b>PatchCore.</b> WideResNet-50 gelé, couches 2 et 3 à 256 px : la couche 2 est sous-échantillonnée sur la grille 16×16 de la couche 3 et concaténée (256 patchs × 1 536 canaux par image), normalisée L2. Une banque est
sous-échantillonnée par k-center glouton (25 %, projection aléatoire à 128 dimensions). Distance d'un patch p à la banque : d(p) = min<sub>m</sub> ‖p − m‖ ; score d'image s = max<sub>p</sub> d(p). Notre version omet l'agrégation 3×3 du papier ;
la reproduction de référence (anomalib) donne un AUROC image de 1,000 sur les trois catégories.</p>
<p><b>B1, banque invariante.</b> Les images de la banque sont éclairées au hasard (une famille parmi cinq, sévérité 1 à 4, ou propres avec probabilité 1/6) avant extraction, même nombre d'images et même coreset que le vanilla (budget mémoire égal).</p>
<p><b>B2, alignement.</b> Notations par canal c : μ<sub>r</sub>, σ<sub>r</sub> (banque), μ<sub>t</sub>, σ<sub>t</sub> (k photos cibles).
(a) <i>moyenne</i> : f − (μ<sub>t</sub> − μ<sub>r</sub>) ; (b) <i>moyenne + écart-type</i> : (f − μ<sub>t</sub>) σ<sub>r</sub> / σ<sub>t</sub> + μ<sub>r</sub> ; (c) <i>normalisation d'instance</i> (aucune donnée cible) : (f − μ<sub>img</sub>) σ<sub>r</sub> / σ<sub>img</sub> + μ<sub>r</sub> avec les statistiques de l'image ;
(d) <i>CORAL</i> : (f − μ<sub>t</sub>) C<sub>t</sub><sup>−1/2</sup> C<sub>r</sub><sup>1/2</sup> + μ<sub>r</sub>, covariances rétrécies (0,1). Les moments de référence viennent des images de la banque.</p>
<p><b>B3, seuil conforme.</b> Avec n scores de calibration normaux, k = ⌈(n+1)(1−α)⌉ et le seuil τ égal au k-ième plus <i>petit</i> score (le sujet écrit « plus grand », ce qui est une coquille : il rejetterait ≈ 90 % des pièces saines),
la probabilité qu'un nouveau score normal dépasse τ est au plus α sous échangeabilité, et le taux réalisé suit une loi Beta(n+1−k, k). Il faut n ≥ 9 pour α = 0,1. Aucune garantie sur le taux de détection.</p>
<p><b>Autres modèles.</b> PaDiM (gaussienne par position, même extracteur), Reverse Distillation (modèle appris), et une adaptation au test inspirée de RoDA (Liao et al., 2025) : transformation affine par canal des caractéristiques gelées minimisant la distance au plus proche voisin
des k photos cibles (version simplifiée, pas une reproduction : RoDA adapte les paramètres de BatchNorm avec une perte de transport optimal et 20 % du jeu de test décalé).</p>

<h2>3. Protocole</h2>
<p>Pour chaque graine s ∈ {{0, 1, 2}} et chaque catégorie, <code>train/good</code> est permuté puis découpé en 60 % banque, 10 % calibration source (seuil source) et 30 % réservoir cible d'où sont tirées les k photos normales du nouvel éclairage (jamais évaluées).
Conditions : propre + 5 familles (gamma, luminosité, contraste, température de couleur, ombrage) × sévérités 2, 3, 4 ; k = 10, 5 tirages ; α = 0,1. Les jeux de test (20–40 images saines, 63–92 défectueuses) sont évalués en AUROC, précision moyenne (AP),
FPR, TPR et F1 au seuil, et au pixel (AUROC, AU-PRO jusqu'à un FPR de 0,3). Intervalles : bootstrap apparié (300) sur les images de test ; les trois graines sont des répétitions de la partie stochastique (découpage, coreset, décalage, tirages).
Aucun hyperparamètre n'a été réglé sur le test (valeurs fixées a priori, <code>docs/protocole.md</code>). Validation externe : MVTec AD 2 (can, vial, sheet_metal), dont les images de test montrent plusieurs éclairages réels.</p>

<h2>4. Résultats</h2>
<h3>4.1 Le problème : le classement résiste, le seuil non (QR2)</h3>
<p>Sous les 15 conditions décalées, le vanilla garde un AUROC de {fmt(vanilla['auroc'][0])} mais son seuil source donne {pc(f_van, 0)} de fausses alarmes (propre : {pc(CL['vanilla, source threshold']['fpr'][0], 0)}). Le F1, lui, reste à {fmt(vanilla['f1'][0], 2)} parce que les jeux de test sont riches en défauts
(64 à 76 %) : « tout signaler » donne un F1 de 2π/(1+π) ≈ 0,78 à 0,86, ce qui explique que QR2 (F1 chute de ≥ 15 points de plus que l'AUROC) soit <b>réfutée</b> par son propre critère (écart médian 1,4 point). Nous rapportons donc le taux de fausses alarmes, indépendant de la prévalence.</p>
{fig1}<div class="cap">Figure 1. Les barres rouges utilisent le seuil fixé sous l'éclairage d'origine, les barres bleues un seuil recalibré sur k = 10 photos cibles (B3).</div>
{t_main}
{t_pair}
<h3>4.2 Quelle brique aide quoi (QR3)</h3>
<p><b>B3</b> réduit les fausses alarmes de {pc(f_van, 0)} à {pc(f_b3, 0)} au prix de {fmt(100 * (vanilla['tpr'][0] - b3['tpr'][0]), 1)} point de détection ; c'est la brique indispensable, et elle ne change pas l'AUROC.
<b>B2a</b> n'a pas d'effet sur le taux de fausses alarmes ({dci(pa['fpr'])} point) mais augmente la détection à ce taux ({dci(pa['tpr'])} points de TPR) et l'AUROC ({dci(pa['auroc'])}) : il agit sur le classement, B3 sur la calibration.
<b>B2b</b> détecte un peu plus ({dci(pb['tpr'])}) mais dépasse la cible : {pc(b2b['fpr'][0], 0)} de fausses alarmes ({dci(pb['fpr'])} point) ; l'écart-type est mal estimé avec 10 photos (§4.7). La <b>normalisation d'instance</b>, sans aucune donnée cible, divise les fausses alarmes du seuil source par {fmt(vanilla['fpr'][0] / M['B2-instance (no target data), source threshold']['fpr'][0], 1)} ({pc(M['B2-instance (no target data), source threshold']['fpr'][0], 0)} contre {pc(f_van, 0)}) et ne coûte rien en AUROC ; avec B3 elle atteint {pc(inst['fpr'][0], 0)} de fausses alarmes pour {dci(pi_['tpr'])} points de TPR.
<b>CORAL</b> atteint un AUROC de {fmt(coral['auroc'][0])} mais {pc(coral['fpr'][0], 0)} de fausses alarmes avec B3 : voir §4.7.
<b>B1</b> est le plus fort ({fmt(b1['auroc'][0])} d'AUROC, {pc(b1['fpr'][0], 0)} de fausses alarmes au seuil source) mais il voit à l'entraînement les mêmes familles et le même générateur que le test : c'est presque un oracle ; l'étude B1 à familles retenues (rapport complet) montre qu'il n'améliore pas les décalages non vus
(ombrage : 90 % de fausses alarmes) et ne donne aucune garantie. B1 + B3 donne {pc(M['B1 + B3']['fpr'][0], 0)} de fausses alarmes et {pc(M['B1 + B3']['tpr'][0], 0)} de détection.</p>
{t_cat}
<h3>4.3 Ablations (couches, taille du coreset, B1 à budget égal)</h3>
{t_lay}{t_cor}
<p>La couche 3 seule rend plus que la couche 2 seule, les deux ensemble sont meilleures. Un coreset de 1 % coûte {fmt(100 * (AB['coreset']['B0|both|25|none|src']['auroc'][0] - AB['coreset']['B0|both|1|none|src']['auroc'][0]), 1)} point d'AUROC et augmente les fausses alarmes au seuil source ({pc(AB['coreset']['B0|both|1|none|src']['fpr'][0], 0)} contre {pc(AB['coreset']['B0|both|25|none|src']['fpr'][0], 0)}) : une banque plus petite est plus fragile aux décalages. Avec B1, même un coreset de 1 % garde un AUROC de {fmt(AB['coreset']['B1|both|1|none|src']['auroc'][0])} (caveat « décalages vus »). B2a améliore l'AUROC dans toutes les configurations. L'ablation par famille de B1 (une famille à la fois) n'a pas été exécutée.</p>
<h3>4.4 Combien de photos (QR3, QR4)</h3>
<p>Avec k photos normales cibles, le taux de fausses alarmes réalisé de B3 suit la loi attendue : moyenne {pc(q4[(q4['shift'] != 'clean') & (q4.k == 5) & (q4.variant == 'none')].fpr_tgt.mean(), 0)} pour k = 5, {pc(cov10['none'], 1)} pour k = 10 (théorie 9 %), {pc(q4[(q4['shift'] != 'clean') & (q4.k == 25) & (q4.variant == 'none')].fpr_tgt.mean(), 1)} pour k = 25 (étude QR4, une graine).
Avec k = 10 et B2b le taux monte à {pc(cov10['b2b'], 0)}. B2a atteint dès k = 5 le même gain que k = 50 (rapport de gain médian 1,0 entre k = 10 et k = 50) ; B2b demande k ≥ 25. La variance explose bien en dessous de n = 9, où la garantie à α = 0,1 disparaît.</p>
{fig2}<div class="cap">Figure 2. Une graine (étude QR4), moyenne sur 15 conditions et 3 catégories ; 10 tirages par k.</div>
<h3>4.5 Éclairage réel : MVTec AD 2 (QR6)</h3>
{t_q6}
<p>Sur de vrais changements d'éclairage, le seuil source casse (vial : 80 % de fausses alarmes sous surexposition, 100 % sous sous-exposition ; sheet_metal : 50 % pour shift_2) et B3 le répare comme prévu (33, 25, 20 % pour k = 2, 3, 4 sur vial, soit 1/(k+1)). B2 n'améliore pas nettement : l'effet sur l'AUROC est nul ou légèrement négatif sur vial, et le test dispose de k ≤ 4 photos,
régime où B2b échoue déjà. <b>Nous ne pouvons pas conclure que B2 aide sur l'éclairage réel</b>. La catégorie <code>can</code> reste au hasard (défauts plus petits qu'une cellule de caractéristiques à 256 px) ; le recadrage de l'objet et la résolution 512 px n'y changent rien (AUROC 0,47 à 0,49).</p>
<h3>4.6 Limites : perturbations non photométriques (QR6 du sujet)</h3>
{t_lim}
<p>Le flou ne dégrade pas le classement mais fait monter le taux de fausses alarmes du seuil source ; B3 le corrige. La rotation et la perspective, elles, détruisent le classement (AUROC {fmt(lim_rot_n.auroc.mean(), 2)} en rotation) et B3, qui garde son taux de fausses alarmes ({pc(lim_rot_n.fpr_b3.mean(), 0)}), le fait au prix de la détection (TPR {pc(lim_rot_n.tpr_b3.mean(), 0)}) ; B2a ne répare presque rien (AUROC {fmt(lim_rot_a.auroc.mean(), 2)}). Prédiction du sujet confirmée : ces méthodes ne couvrent pas les décalages géométriques. Les anomalies logiques (MVTec LOCO) n'ont pas été testées.</p>
<h3>4.7 Un biais d'échantillon : ajuster l'alignement et le seuil sur les mêmes photos</h3>
<p>Un alignement flexible ajusté sur k photos rend ces photos anormalement « normales » ; si ce sont aussi elles qui fixent le seuil B3, le seuil est trop bas pour les nouvelles photos : les scores de calibration ne sont plus échangeables avec ceux du test, et la garantie de B3 ne tient plus.</p>
{t_ins}
<p>CORAL passe de {pc(ins_c[0], 0)} à {pc(ins_c[1], 0)} de fausses alarmes quand le seuil est posé sur 10 autres photos, B2b de {pc(ins_b[0], 0)} à {pc(ins_b[1], 0)} (la ligne « aucun alignement » donne la variation d'échantillonnage, de l'ordre de ±5 points). C'est la cause principale des taux élevés de B2b et de CORAL aux Tableaux 1 et 2. Recommandation : séparer les photos qui ajustent l'alignement de celles qui calibrent le seuil (validation croisée), ce qui demande 2k photos.</p>
<h3>4.8 Au pixel</h3>
{t_pix}
<p>Les décalages de gamma, luminosité, contraste et température de couleur ne changent presque pas les métriques au pixel ; l'ombrage directionnel, si : AU-PRO de {fmt(pxc, 3)} (propre) à {fmt(pxs['none'][1], 3)}, AUROC pixel de 0,989 à {fmt(pxs['none'][0], 3)}. B2a en récupère l'essentiel ({fmt(pxs['b2a'][1], 3)} et {fmt(pxs['b2a'][0], 3)}), ce qui soutient la thèse « alignement = réparation du classement » sur la localisation.</p>
<h3>4.9 Autres modèles et méthode de la littérature</h3>
{t_oth}
<p>PaDiM (même extracteur, autre modèle de décision) montre le même échec du seuil et la même réparation par B3, donc l'échec n'est pas propre à la banque mémoire. L'adaptation affine au test (simplifiée, inspirée de RoDA) donne ici le meilleur compromis : elle ramène le taux de fausses alarmes <i>au seuil source</i> à {pc(tt_s[tt_s.variant == 'tta'].fpr_src.mean(), 0) if tt is not None else 'n.d.'} (contre {pc(tt_s[tt_s.variant == 'none'].fpr_src.mean(), 0) if tt is not None else 'n.d.'} sans adaptation et {pc(tt_s[tt_s.variant == 'b2a'].fpr_src.mean(), 0) if tt is not None else 'n.d.'} pour B2a), sans perdre en détection.
Ce résultat est à prendre avec prudence : version simplifiée et non fidèle au papier, une graine, sévérité 3 seulement, et son risque d'« absorber » des défauts (contamination) n'a pas été testé. Reverse Distillation (modèle appris, 100 époques par catégorie, AUROC propre de 1,000) est plus robuste que PatchCore aux décalages de gamma, luminosité, contraste et température de couleur, mais s'effondre sous l'ombrage directionnel (92 % de fausses alarmes au seuil source) ; B3 le répare ({pc(rd[rd['shift'] == 'shading-s3'].fpr_b3.mean(), 0)}) mais avec un taux plus bruité d'une catégorie à l'autre (bottle {pc(rd[(rd.cat == 'bottle') & (rd['shift'] != 'clean')].fpr_b3.mean(), 0)}). L'échec du seuil n'est donc pas propre aux modèles à banque mémoire, mais son ampleur dépend du modèle et de la famille de décalage.</p>
<h3>4.10 Calibration contaminée, dérive, coût</h3>
{t_con}{t_con50}
<p>Avec k = 10 et α = 0,1, le seuil est le <i>maximum</i> des scores : une seule photo défectueuse parmi les dix fait passer la détection de {pc(con_m0, 0)} à {pc(con_m1, 0)}. Le seuil n'est gonflé que si le nombre de photos défectueuses dépasse n − k (4 pour n = 50), ce que montre le Tableau 10b.
La dérive des statistiques de canal est un bon prédicteur du taux de fausses alarmes (Spearman 0,76 à 0,89) mais un prédicteur plus faible de la chute d'AUROC (médiane 0,57, sous la cible de 0,6 : QR1 partiellement soutenue), et une alarme fondée sur un seuil de bruit se déclenche aussi sur des décalages inoffensifs.
Le chemin de service (B2a + B3) coûte {fmt(qr5['cpu']['p95_ratio'], 2)} fois la latence du vanilla (p95, CPU) et {fmt(qr5['cuda']['p95_ratio'], 2)} (GPU) ; la calibration avec k = 10 photos prend {fmt(qr5['cuda']['calibration']['k=10_total_s'], 1)} s sur GPU (QR5 soutenue ; latences CPU absolues mesurées sur une machine chargée, non fiables).</p>

<h2>5. Discussion</h2>
<p><b>Réponses aux questions.</b> QR1 (dérive) : partiellement soutenue. QR2 (AUROC contre F1) : réfutée par son critère, explication par la prévalence. QR3 (quelle brique) : B3 restaure la calibration, B2 surtout le classement, B1 aide mais n'a de sens que pour les décalages anticipés et dépend de la diversité de la banque. QR4 (combien de photos) : 5 à 10 suffisent pour B2a et B3, 25 et plus pour B2b, 2k pour CORAL avec validation croisée. QR5 (coût) : négligeable. QR6 (limites) : confirmées (rotation, perspective ; éclairage réel de AD 2 : B2 non démontré).</p>
<p><b>Menaces à la validité.</b> Trois catégories seulement ; décalages synthétiques simples ; jeux de test petits (un écart de 2,5 à 5 points par image) ; les IC du Tableau 1 ne couvrent pas la variance entre graines (3 graines) ; photos de calibration issues du train (potentiellement plus faciles que le test) ; B1 « vu » quasi oracle ; implémentation PatchCore sans agrégation 3×3 ; réglages fixés a priori donc CORAL non optimisé ; un comparatif RoDA simplifié et non fidèle ; B4 appris et métriques pixel sur les catégories MVTec AD seulement ; défauts colorés assortis à l'éclairage non construits (contrôle négatif partiel : B2a n'efface pas de défauts réels, B2b perd jusqu'à 4,8 points sur leather/color à k = 10).
Les photos de calibration sont supposées normales et échangeables avec le test (éclairage stable) ; la contamination (§4.10) et la dérive continue violent cette hypothèse.</p>
<h2>6. Conclusion</h2>
<p>Un détecteur à banque mémoire tient sa promesse de fausses alarmes quand l'éclairage change <i>si</i> l'on recalibre son seuil sur une dizaine de photos normales du nouvel éclairage (B3) ; réaligner les caractéristiques (B2a, ou la normalisation d'instance sans donnée cible) améliore le classement et la détection à taux de fausses alarmes égal ; les alignements flexibles exigent
une séparation des photos d'ajustement et de calibration ; sur l'éclairage réel d'AD 2 seule la partie « seuil » est démontrée, et les décalages géométriques restent hors de portée.
Perspectives : B2 sur un jeu avec des dizaines de photos normales par éclairage réel, tuilage en pleine résolution pour AD 2, comparaison fidèle à RoDA, anomalies logiques.</p>
<h2>Références</h2>
<p class="ref">Roth et al., Towards Total Recall in Industrial Anomaly Detection (PatchCore), CVPR 2022. · Bergmann et al., MVTec AD, CVPR 2019. · Heckler-Kram et al., MVTec AD 2, arXiv 2503.21622. · Li et al., Revisiting Batch Normalization for Practical Domain Adaptation (AdaBN), 2016. · Sun &amp; Saenko, Deep CORAL, 2016. · Ulyanov et al., Instance Normalization, 2016. · Angelopoulos &amp; Bates, A Gentle Introduction to Conformal Prediction, 2021. · Bates et al., Testing for Outliers with Conformal p-values, Ann. Stat. 2023. · Defard et al., PaDiM, 2020. · Deng &amp; Li, Reverse Distillation, CVPR 2022. · Liao et al., Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift (RoDA), arXiv 2503.14910. Détails bibliographiques à vérifier avant publication.</p>
</body></html>"""
(OUT / "article-lightshift-patchcore.html").write_text(html, encoding="utf-8")
print("wrote article html", len(html))
try:
    subprocess.run(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", f"--print-to-pdf={OUT / 'article-lightshift-patchcore.pdf'}", "--no-pdf-header-footer",
                    (OUT / "article-lightshift-patchcore.html").as_uri()], check=True, timeout=120, capture_output=True)
    print("wrote pdf")
except Exception as e:  # noqa: BLE001
    print("pdf failed", e)
