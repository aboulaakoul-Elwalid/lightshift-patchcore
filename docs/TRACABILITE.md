# Traçabilité : chaque chiffre, son script, son implémentation et sa version

Généré par `scripts/make_traceability.py`. La dernière colonne est le dernier commit qui a modifié le dossier de résultats.

## Implémentations

* **A** : anomalib 2.5.0, PatchCore complet (reproduction)
* **B** : pipeline du pilote (coreset à pas régulier, remplacé)
* **C** : pipeline maison src/lightshift (coreset glouton, sans agrégation 3x3)
* **D** : modules anomalib 2.5.0 (Reverse Distillation) entraînés ici

Le pipeline maison (C) diffère du PatchCore publié : pas d'agrégation locale 3x3 des caractéristiques, pas de réduction de la dimension des patchs à 1 024 (nous gardons 1 536), distance au plus proche voisin seul (k = 1, sans repondération du score par les voisins), image redimensionnée à 256 px sans recadrage ; coreset glouton sur une projection aléatoire à 128 dimensions. Les chiffres de la reproduction (A) et ceux de la grille (C) ne sont donc pas comparables à la décimale ; le pipeline C est comparé à lui-même.

## Environnement

| composant | version |
|---|---|
| Python | 3.12.11 |
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| timm | 1.0.31 |
| anomalib | 2.5.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| scipy | 1.18.1 |
| pillow | 13.0.0 |
| fastapi | 0.163.1 |
| matériel | NVIDIA RTX 3060 (12 Go) ; machine partagée |
| commit au moment de la génération | `f5dc604` |

## Matrice

| id | résultat | script | impl. | données / effectifs | graines | dossier | dernier commit |
|---|---|---|---|---|---|---|---|
| R1 | Reproduction PatchCore, GO/NO-GO 1 (AUROC image et pixel) | fit_baseline.py | A | MVTec AD bottle/hazelnut/leather, test officiel complet | 0 | receipts/ | ebcaff2 2026-11-16 |
| R2 | Ajustements AD 2 (AUROC image can/vial/sheet_metal) | fit_baseline.py | A | AD 2 test_public, sans découpage du test | 0 | receipts/ | ebcaff2 2026-11-16 |
| R3 | Paquet de soumission AD 2 (cartes .tiff + masques) | build_submission.py | B | AD 2 test_private et test_private_mixed, 8 catégories ; aucun score officiel | 0 | results/mad2_submission/ (non versionné) | non versionné |
| R4 | Pilote de décalage (superseded) | pilot_shift_eval.py | B | MVTec AD, 3 catégories | 0 | results/pilot/ | 03bfda2 2026-11-23 |
| R5 | QR1 dérive contre précision | qr1_drift.py | C | MVTec AD, 3 catégories, 5 familles x 5 sévérités | 0 | results/qr1/ | 03bfda2 2026-11-23 |
| R6 | QR3/QR4 courbe en k (B2, B3) | qr4_ncurve.py, qr4_analyze.py | C | MVTec AD, k in {0,5,10,25,50}, 5 tirages | 0 | results/qr4/ | 03bfda2 2026-11-23 |
| R7 | QR5 latence | qr5_latency.py | C | CPU chargé (peu fiable) et RTX 3060 | 0 | results/qr5/ | 03bfda2 2026-11-23 |
| R8 | QR6 éclairage réel AD 2 (B2, B3) | qr6_natural.py | C | AD 2 can/vial/sheet_metal, 20 à 60 images par condition | 0 | results/qr6/ | 03bfda2 2026-11-23 |
| R9 | B1 banque augmentée (première étude) | run_extra.py b1 | C | MVTec AD, 3 catégories | 0 | results/b1/ | 03bfda2 2026-11-23 |
| R10 | Contamination de la calibration | contamination.py | C | MVTec AD, k = 10 et 50 | 0 | results/contamination/ | 03bfda2 2026-11-23 |
| R11 | Grille complète (B1, B2 a/b/instance/CORAL, B3), ablations | full_grid.py, grid_analyze.py | C | MVTec AD, 15 conditions, IC bootstrap sur les images de test | 0, 1, 2 | results/grid/ | 5a4e94c 2026-12-12 |
| R12 | Biais dans l'échantillon | insample_check.py | C | MVTec AD, 3 catégories | 0 | results/insample/ | b78d66a 2026-12-10 |
| R13 | Limites : flou, perspective, rotation | qr6_limits.py | C | MVTec AD, sévérités 2 à 4 | 0 | results/limits/ | b78d66a 2026-12-10 |
| R14 | Métriques au pixel (AU-PRO, AUROC pixel) | pixel_shift.py | C | MVTec AD, cartes 16x16 sur-échantillonnées à 256 et lissées (gaussienne, σ = 4) | 0 | results/pixel/ | b78d66a 2026-12-10 |
| R15 | Contrôle négatif (défauts effacés ?) | negctl.py | C | MVTec AD, 12 types de défauts | 0 | results/negctl/ | b78d66a 2026-12-10 |
| R16 | Alarme de dérive | drift_alarm.py | C | MVTec AD, 25 conditions par catégorie | 0 | results/drift_alarm/ | b78d66a 2026-12-10 |
| R17 | B4a PaDiM (autre modèle) | b4_padim.py | C | MVTec AD, 3 catégories | 0 | results/b4/ | b78d66a 2026-12-10 |
| R18 | B4a Reverse Distillation (+ sensibilité 30/100/200 époques) | b4_rd.py | D | MVTec AD, 3 catégories, entraîné ici | 0 | results/rd/ | f5dc604 2026-12-12 |
| R19 | B5 recadrage et résolution 512 | b5_crop.py | C | AD 2 can et vial | 0 | results/b5/ | b78d66a 2026-12-10 |
| R20 | B1 une famille à la fois | b1_family.py | C | MVTec AD, 5 familles | 0, 1 | results/b1family/ | f5dc604 2026-12-12 |
| R21 | B4b adaptateur appris du sujet | b4_adapter.py | C | MVTec AD, rangs 64/256/plein | 0 | results/b4adapter/ | f5dc604 2026-12-12 |
| R22 | Adaptation au test inspirée de RoDA (simplifiée) | baseline_tta.py | C | MVTec AD, sévérité 3 | 0 | results/tta/ | b78d66a 2026-12-10 |
| R23 | RoDA-BN (BatchNorm + Sinkhorn) | roda_bn.py | C | MVTec AD, sévérité 3 | 0 | results/roda/ | f5dc604 2026-12-12 |
| R24 | Généralité VisA et MVTec LOCO | generality.py | C | VisA (4 cat.), LOCO (3 cat.), <= 300 images normales | 0, 1 | results/generality/ | f5dc604 2026-12-12 |
