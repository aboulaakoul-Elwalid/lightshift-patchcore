# Guide de reproductibilité

Objectif (GO/NO-GO 3) : qu'une équipe tierce reproduise les résultats depuis le dépôt seul.

## 1. Installation

```bash
git clone https://github.com/aboulaakoul-Elwalid/lightshift-patchcore && cd lightshift-patchcore
uv sync --extra dev            # ou : pip install -e ".[dev]"
uv run pytest                  # tests (conforme, alignement B2, décalages, PatchCore, API)
```

## 2. Données (non incluses, licence CC BY-NC-SA 4.0)

* MVTec AD : télécharger bottle, hazelnut, leather (`scripts/dl_mvtec_ad.py` ou le site officiel) puis régler `MVT` en tête de `scripts/qr4_ncurve.py`.
* MVTec AD 2 : télécharger can, vial, sheet_metal puis régler `AD2` dans `scripts/qr6_natural.py`.

## 3. Reproduire dans l'ordre

| étape | commande | sortie | durée indicative (GPU 12 Go) |
|---|---|---|---|
| reproduction de PatchCore | `scripts/fit_baseline.py` (`--extra fits`) | `receipts/` | quelques minutes / catégorie |
| courbe en n (QR3/QR4) | `scripts/qr4_ncurve.py` puis `scripts/qr4_analyze.py` | `results/qr4/` | ≈ 30 min |
| dérive (QR1) | `scripts/qr1_drift.py` | `results/qr1/` | ≈ 15 min |
| éclairage réel (QR6) | `scripts/qr6_natural.py` | `results/qr6/` | ≈ 20 min |
| grille complète, 3 graines | `scripts/full_grid.py` puis `scripts/grid_analyze.py` | `results/grid/` | plusieurs heures |
| limites (flou, perspective) | `scripts/qr6_limits.py` | `results/limits/` | ≈ 30 min |
| contrôles et second modèle | `negctl.py`, `drift_alarm.py`, `b4_padim.py`, `b5_crop.py` | `results/negctl/`, … | ≈ 1 h |
| rapport pédagogique | `scripts/build_learning_report.py` | `results/report/` | secondes |

Les tirages sont semés (graine de découpage, de coreset, de décalage et des tirages de photos cibles).

## 4. Démonstrateur

```bash
uv run python scripts/export_banks.py bottle hazelnut leather
uv run uvicorn main:app --port 8021 --app-dir app        # http://127.0.0.1:8021   (/health, /metrics, /api/*)
docker compose up --build                                  # API :8021, tableau de bord :8501, MLflow :5000
```

## 5. Suivi MLflow

`uv run python scripts/log_mlflow.py` enregistre un run par expérience (paramètres, métriques de `results/`) dans `./mlflow.db` ;
`mlflow ui --backend-store-uri sqlite:///mlflow.db` pour les consulter. Nécessite `pip install -e ".[mlops]"`.

## 6. Contrôle de reproduction et limites connues

Une équipe paire peut suivre `docs/FICHE_REPRODUCTION.md` (clone, `pytest`, `scripts/repro_check.py` : attendu PASS). Les versions et la correspondance chiffre-script sont dans `docs/TRACABILITE.md`.

L'image a été construite avec Podman (stockage sur un disque secondaire) et testée (`/health`) ; elle n'est pas publiée sur un registre. Le CI (`.github/workflows/ci.yml`) exécute les tests unitaires.
Les temps de CPU ont été mesurés sur une machine partagée et chargée : seuls les rapports de latence sont fiables.
