"""Traceability matrix: each reported result -> script, implementation, data and sample sizes, seeds, output folder and the commit that last changed it.
Writes docs/TRACABILITE.md and report/typst/generated/trace.typ. Implementations:
  A = anomalib 2.5.0 Patchcore (reproduction)            B = pilot pipeline scripts/pilot_shift_eval.py (strided coreset, superseded)
  C = in-house src/lightshift (greedy k-center coreset)  D = anomalib 2.5.0 Reverse Distillation modules, trained here (+ src/lightshift thresholds)
"""
import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def q(x):
    return '"' + str(x).replace('\\', '\\\\').replace('"', '\\"') + '"'


ROWS = [
    # (id, result, script, impl, data / n, seeds, results folder)
    ("R1", "Reproduction PatchCore, GO/NO-GO 1 (AUROC image et pixel)", "fit_baseline.py", "A", "MVTec AD bottle/hazelnut/leather, test officiel complet", "0", "receipts/"),
    ("R2", "Ajustements AD 2 (AUROC image can/vial/sheet_metal)", "fit_baseline.py", "A", "AD 2 test_public, sans découpage du test", "0", "receipts/"),
    ("R3", "Paquet de soumission AD 2 (cartes .tiff + masques)", "build_submission.py", "B", "AD 2 test_private et test_private_mixed, 8 catégories ; aucun score officiel", "0", "results/mad2_submission/ (non versionné)"),
    ("R4", "Pilote de décalage (superseded)", "pilot_shift_eval.py", "B", "MVTec AD, 3 catégories", "0", "results/pilot/"),
    ("R5", "QR1 dérive contre précision", "qr1_drift.py", "C", "MVTec AD, 3 catégories, 5 familles x 5 sévérités", "0", "results/qr1/"),
    ("R6", "QR3/QR4 courbe en k (B2, B3)", "qr4_ncurve.py, qr4_analyze.py", "C", "MVTec AD, k in {0,5,10,25,50}, 5 tirages", "0", "results/qr4/"),
    ("R7", "QR5 latence", "qr5_latency.py", "C", "CPU chargé (peu fiable) et RTX 3060", "0", "results/qr5/"),
    ("R8", "QR6 éclairage réel AD 2 (B2, B3)", "qr6_natural.py", "C", "AD 2 can/vial/sheet_metal, 20 à 60 images par condition", "0", "results/qr6/"),
    ("R9", "B1 banque augmentée (première étude)", "run_extra.py b1", "C", "MVTec AD, 3 catégories", "0", "results/b1/"),
    ("R10", "Contamination de la calibration", "contamination.py", "C", "MVTec AD, k = 10 et 50", "0", "results/contamination/"),
    ("R11", "Grille complète (B1, B2 a/b/instance/CORAL, B3), ablations", "full_grid.py, grid_analyze.py", "C", "MVTec AD, 15 conditions, IC bootstrap sur les images de test", "0, 1, 2", "results/grid/"),
    ("R12", "Biais dans l'échantillon", "insample_check.py", "C", "MVTec AD, 3 catégories", "0", "results/insample/"),
    ("R13", "Limites : flou, perspective, rotation", "qr6_limits.py", "C", "MVTec AD, sévérités 2 à 4", "0", "results/limits/"),
    ("R14", "Métriques au pixel (AU-PRO, AUROC pixel)", "pixel_shift.py", "C", "MVTec AD, cartes 16x16 sur-échantillonnées à 256 et lissées (gaussienne, σ = 4)", "0", "results/pixel/"),
    ("R15", "Contrôle négatif (défauts effacés ?)", "negctl.py", "C", "MVTec AD, 12 types de défauts", "0", "results/negctl/"),
    ("R16", "Alarme de dérive", "drift_alarm.py", "C", "MVTec AD, 25 conditions par catégorie", "0", "results/drift_alarm/"),
    ("R17", "B4a PaDiM (autre modèle)", "b4_padim.py", "C", "MVTec AD, 3 catégories", "0", "results/b4/"),
    ("R18", "B4a Reverse Distillation (+ sensibilité 30/100/200 époques)", "b4_rd.py", "D", "MVTec AD, 3 catégories, entraîné ici", "0", "results/rd/"),
    ("R19", "B5 recadrage et résolution 512", "b5_crop.py", "C", "AD 2 can et vial", "0", "results/b5/"),
    ("R20", "B1 une famille à la fois", "b1_family.py", "C", "MVTec AD, 5 familles", "0, 1", "results/b1family/"),
    ("R21", "B4b adaptateur appris du sujet", "b4_adapter.py", "C", "MVTec AD, rangs 64/256/plein", "0", "results/b4adapter/"),
    ("R22", "Adaptation au test inspirée de RoDA (simplifiée)", "baseline_tta.py", "C", "MVTec AD, sévérité 3", "0", "results/tta/"),
    ("R23", "RoDA-BN (BatchNorm + Sinkhorn)", "roda_bn.py", "C", "MVTec AD, sévérité 3", "0", "results/roda/"),
    ("R24", "Généralité VisA et MVTec LOCO", "generality.py", "C", "VisA (4 cat.), LOCO (3 cat.), <= 300 images normales", "0, 1", "results/generality/"),
]
IMPL = {"A": "anomalib 2.5.0, PatchCore complet (reproduction)", "B": "pipeline du pilote (coreset à pas régulier, remplacé)",
        "C": "pipeline maison src/lightshift (coreset glouton, sans agrégation 3x3)", "D": "modules anomalib 2.5.0 (Reverse Distillation) entraînés ici"}


def last_commit(path):
    p = path.split(" ")[0].rstrip("/")
    if not (REPO / p).exists() and p.startswith("results/mad2"):
        return "non versionné"
    out = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short", "--", p], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return out or "non versionné"


def ver(p):
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return "-"


env = {"Python": sys.version.split()[0], **{p: ver(p) for p in ("torch", "torchvision", "timm", "anomalib", "numpy", "scikit-learn", "pandas", "scipy", "pillow", "fastapi")}}
head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
rows = [(i, r, s, im, d, sd, o, last_commit(o)) for i, r, s, im, d, sd, o in ROWS]

md_lines = ["# Traçabilité : chaque chiffre, son script, son implémentation et sa version", "",
            "Généré par `scripts/make_traceability.py`. La dernière colonne est le dernier commit qui a modifié le dossier de résultats.", "",
            "## Implémentations", ""] + [f"* **{k}** : {v}" for k, v in IMPL.items()] + [
    "", "Le pipeline maison (C) diffère du PatchCore publié : pas d'agrégation locale 3x3 des caractéristiques, pas de réduction de la dimension des patchs à 1 024 "
    "(nous gardons 1 536), distance au plus proche voisin seul (k = 1, sans repondération du score par les voisins), image redimensionnée à 256 px sans recadrage ; "
    "coreset glouton sur une projection aléatoire à 128 dimensions. Les chiffres de la reproduction (A) et ceux de la grille (C) "
    "ne sont donc pas comparables à la décimale ; le pipeline C est comparé à lui-même.", "",
    "## Environnement", "", "| composant | version |", "|---|---|"] + [f"| {k} | {v} |" for k, v in env.items()] + [
    f"| matériel | NVIDIA RTX 3060 (12 Go) ; machine partagée |", f"| commit au moment de la génération | `{head}` |", "",
    "## Matrice", "", "| id | résultat | script | impl. | données / effectifs | graines | dossier | dernier commit |", "|---|---|---|---|---|---|---|---|"]
md_lines += [f"| {' | '.join(r)} |" for r in rows]
(REPO / "docs" / "TRACABILITE.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

body = ",\n".join("(" + ", ".join(q(c) for c in (r[0], r[1], r[2], r[3], r[4], r[5], r[7])) + ",)" for r in rows)
envrow = ", ".join(f"{k} {v}" for k, v in env.items())
typ = ("#import \"../ensa_style.typ\": *\n"
       f"#let trace-env = {q(envrow + '. Commit : ' + head)}\n"
       "#let t-trace = styled-table((0.9cm, 4.4cm, 2.8cm, 0.9cm, 4.1cm, 1.1cm, 2.2cm), (\"Id\", \"Résultat\", \"Script\", \"Impl.\", \"Données / effectifs\", \"Graines\", \"Dernier commit\"), text-cols: true, (\n"
       + body + ",\n))\n")
(REPO / "report/typst/generated/trace.typ").write_text(typ, encoding="utf-8")
print("trace ok", len(rows), head)
