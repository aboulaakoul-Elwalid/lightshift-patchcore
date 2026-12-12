# Fiche de reproduction par une équipe paire (jalon GO/NO-GO 3 du sujet)

**État : non réalisée par une équipe tierce.** Cette fiche permet à une équipe paire de le faire en ≈ 30 minutes. Le seul contrôle effectué à ce jour est un clone propre
du dépôt public exécuté par l'équipe elle-même (les 22 tests passent), ce qui ne remplace pas une reproduction indépendante.

## Ce dont il faut disposer
* Python 3.12, un GPU conseillé (le CPU fonctionne, plus lentement), ≈ 3 Go d'espace.
* MVTec AD, catégorie **bottle** seulement (licence CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad).

## Étapes
```bash
git clone https://github.com/aboulaakoul-Elwalid/lightshift-patchcore && cd lightshift-patchcore
uv sync --extra dev                      # ou : pip install -e ".[dev]"
uv run pytest                            # attendu : 22 passed
# régler MVT en tête de scripts/qr4_ncurve.py sur le dossier qui contient bottle/
uv run python scripts/repro_check.py     # attendu : PASS (tolérance 0,02 sur 8 valeurs)
```
`scripts/repro_check.py` recalcule, sur bottle et la graine 0, l'AUROC image (sans décalage et avec ombrage de sévérité 3), le taux de fausses alarmes au seuil
source, puis le taux de fausses alarmes et de détection avec B3 (k = 10, 5 tirages), et les compare à `results/repro/expected_bottle.json`.

## À renvoyer à l'équipe
1. La sortie du terminal de `pytest` et de `repro_check.py` (ou `results/repro/last_run.json`).
2. Matériel et versions (`pip freeze | grep -E "torch|timm|numpy|scikit"`).
3. Toute étape de la fiche ou de `docs/REPRODUCIBILITE.md` qui n'était pas claire ou a échoué.

Valeurs attendues (bottle, graine 0) : AUROC propre 1,000 ; AUROC ombrage 0,982 ; fausses alarmes au seuil source sous ombrage 100 % ; après B3, 12 % de fausses alarmes et 97 % de détection.
Les écarts de plus de 0,02 sont à signaler (différence de version de PyTorch/timm possible : timm télécharge les poids préentraînés `wide_resnet50_2`).
