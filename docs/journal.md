# Journal d'expériences

Entrées datées, dans l'ordre. Les décisions et corrections sont conservées, y compris les erreurs. Détail chiffré : `docs/hypotheses.md`
(amendements datés) et `results/*/`. Commits correspondants : `git log`.

| date | action | résultat / décision |
|---|---|---|
| 2026-11-15 | Enregistrement des hypothèses QR1–QR6 (`docs/hypotheses.md`), squelette du dépôt | avant toute expérience |
| 2026-11-15 | **GO/NO-GO 1** : reproduction de PatchCore (anomalib) sur bottle, hazelnut, leather | AUROC image 1,000 ×3 ; reçus dans `receipts/` |
| 2026-11-15/16 | Ajustement sur MVTec AD 2 (can, vial, sheet_metal) | `can` proche du hasard : défauts minuscules (médiane 5,6e-5 de l'image), conforme au papier AD 2, **pas un bug** |
| 2026-11-16 | Pilote (`scripts/pilot_shift_eval.py`), démo, paquet de soumission AD 2 | dégradation réelle établie (faux positifs au seuil fixe) ; **GO/NO-GO 2** franchi |
| 2026-11-22 | Paquet AD 2 validé par le vérificateur officiel (8/8) | l'envoi est manuel (propriétaire) |
| 2026-11-23 | Correction : B2b du pilote multipliait par l'écart-type (bug) ; B2a du pilote utilisait des « jumelles » propres (non déployable) | nouvelles versions déployables `src/lightshift/b2.py`, testées |
| 2026-11-23 | QR4/QR3 (courbe en n), QR1 (dérive), QR5 (latence), QR6 (éclairage réel AD 2), B1, contamination | voir rapport pédagogique, parties D3 à D9 |
| 2026-11-25 | Issues externes #1 à #4 traitées | #3, #4 corrigés ; #1, #2 consignés comme constats |
| 2026-12-09 | Contrôle négatif (B2 efface-t-il des défauts ?), alarme de dérive à nulle bootstrap, B4 (second modèle de décision : PaDiM), B5 (recadrage d'objet) | B2a n'efface rien ; B4 : même échec et même réparation ; B5 : aucun gain |
| 2026-12-10 | Grille complète : B2 (a, b, instance, CORAL), B1, 3 graines, IC bootstrap, ablations (couches, coreset), AP/F1 | B3 : 34 % → 8 % de fausses alarmes ; B2a +2,8 points de détection ; CORAL/B2b surestiment les fausses alarmes |
| 2026-12-10 | Contrôle « dans l'échantillon » (non enregistré) | confirmé : CORAL 76 % → 7 % avec validation croisée |
| 2026-12-10 | Limites (flou, perspective, rotation) ; métriques au pixel ; adaptation au test inspirée de RoDA ; Reverse Distillation | prédiction du sujet confirmée pour la rotation et la perspective ; voir `docs/hypotheses.md` |
| 2026-12-10 | Rapport au format article (`results/report/article-lightshift-patchcore.pdf`), Docker, CI, MLflow, `/health` `/metrics` | livrables logiciels et écrits |

Les entrées suivantes (grille complète, limites QR6, métriques pixel, second modèle appris) sont complétées par `docs/hypotheses.md`.

| 2026-12-12 | Rapport PDF Typst (style ENSA), B1 une famille, adaptateur B4 | voir `results/report/rapport-lightshift-patchcore-fr.pdf` |
| 2026-12-13 | Image Docker (Podman), VisA, MVTec LOCO, RoDA-BN, sensibilité de Reverse Distillation | voir `docs/hypotheses.md` |
| 2026-12-13 | Retour de l'encadrant : protocoles clarifiés (3 implémentations), traçabilité, statut AD 2, nomenclature B4a/B4b, fiche de reproduction | `docs/TRACABILITE.md`, `docs/protocole.md` |
