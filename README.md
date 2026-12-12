# LightShift-PatchCore

PatchCore rendu fiable face aux changements d'éclairage, **sans réentraînement**. Construit et mesuré sur MVTec AD
(bottle, hazelnut, leather) et vérifié sur de vrais changements d'éclairage dans MVTec AD 2.

> **Rapport livrable (français, PDF) :** `results/report/rapport-lightshift-patchcore-fr.pdf`. Réalisé par Elwalid Aboulaakoul et Ahmed Benahmed, ENSA Berrechid, sous l'encadrement de Pr. Hamid Hrimech et Pr. Amina Aboulmira.
>
> **Pour comprendre le projet :** le rapport pédagogique (`results/report/lightshift-learning-report.html`,
> en anglais, aussi servi sur https://lab.elwalid.dev/lightshift/). Il explique la tâche, les mathématiques de PatchCore,
> chaque métrique à la main, les deux corrections (B2, B3), chaque expérience avec ses chiffres, ce qui n'a *pas* été fait,
> et propose des exercices corrigés. Ce README n'est qu'un plan.

## Le résultat en cinq lignes

1. PatchCore mémorise des caractéristiques de patchs normaux et note une image par la distance de son pire patch à tout ce qui est mémorisé.
2. Un changement d'éclairage déplace chaque patch, donc les pièces saines paraissent anormales : le classement (AUROC) résiste bien mieux que le **seuil fixe**
   (taux de fausses alarmes ≈ 34 % en moyenne sur nos décalages, jusqu'à 100 %).
3. **B3** fixe le seuil à partir de k photos normales du nouvel éclairage, avec un taux de fausses alarmes garanti
   (k-ième plus petit score, k = ⌈(n+1)(1−α)⌉). Avec k = 10 et α = 0,1, le taux mesuré est ≈ 10 %, proche de la théorie
   (n+1−k)/(n+1). Il faut n ≥ 9 photos pour α = 0,1.
4. **B2** aligne les statistiques par canal des caractéristiques (moyenne, et éventuellement écart-type) avant la comparaison. Il ne change pas le taux de fausses alarmes ;
   il augmente la détection au même niveau de fausses alarmes là où les scores ont été abîmés (luminosité, ombrage).
5. Les vrais éclairages de MVTec AD 2 (sur-exposé / sous-exposé) cassent aussi le seuil fixe (vial : 80 à 100 % de fausses alarmes) et B3 le répare comme prévu ;
   le bénéfice de B2 sur l'éclairage réel n'est **pas démontré** (trop peu de photos de calibration par condition). Voir le rapport, partie D.

Chaque chiffre est rattaché à un script, une implémentation (anomalib, pilote ou pipeline maison) et un commit dans `docs/TRACABILITE.md`. Aucun score officiel MVTec AD 2 n'existe : le paquet de soumission est conforme au vérificateur (format), pas évalué.
La reproduction par une équipe paire (GO/NO-GO 3) n'est pas faite ; voir `docs/FICHE_REPRODUCTION.md`. Les points ouverts sont listés dans le rapport (§ 10).

## Démarrage rapide (toute machine)

```bash
uv sync --extra dev                 # ou : pip install -e ".[dev]"
uv run pytest                       # 22 tests : conforme, générateur de décalages, alignement B2, cœur PatchCore
uv run python scripts/export_banks.py bottle hazelnut leather   # banques de démo + photos normales mises de côté
uv run uvicorn main:app --port 8021 --app-dir app               # démo sur http://127.0.0.1:8021 (interface en français)
uv run python src/periodic_metrics.py                           # data/metrics_history.csv (nécessite MVTec AD + banques)
LIGHTSHIFT_API=http://127.0.0.1:8021 uv run streamlit run src/dashboard.py   # tableau de bord de suivi + test d'images
uv run python scripts/build_learning_report.py                  # reconstruit le rapport depuis results/
```

Données : MVTec AD dans `/mnt/data-ssd/mvtec_ad_full`, MVTec AD 2 dans `/mnt/data-ssd/mvtec-ad-2`
(modifier les constantes en tête de `scripts/qr4_ncurve.py` / `scripts/qr6_natural.py`). Les jeux de données ne sont pas dans le dépôt (licence CC BY-NC-SA 4.0).

## Reproduire chaque expérience

| question | commande | sortie |
|---|---|---|
| validation de la reproduction | `scripts/fit_baseline.py` (nécessite `--extra fits`) | `receipts/` |
| QR4 + QR3 : k photos contre récupération / couverture | `scripts/qr4_ncurve.py`, `scripts/qr4_analyze.py` | `results/qr4/` |
| QR1 : dérive contre baisse de précision | `scripts/qr1_drift.py` | `results/qr1/` |
| QR5 : latence | `scripts/qr5_latency.py` | `results/qr5/` |
| QR6 : éclairage réel de AD 2 | `scripts/qr6_natural.py` | `results/qr6/` |
| B1 : banque augmentée, mémoire égale | `scripts/run_extra.py b1` | `results/b1/` |
| contamination de la calibration | `scripts/contamination.py` | `results/contamination/` |
| grille complète (B1, B2 a/b/instance/CORAL, B3 ; 3 graines ; IC) | `scripts/full_grid.py`, `scripts/grid_analyze.py` | `results/grid/` |
| limites : flou, perspective, rotation | `scripts/qr6_limits.py` | `results/limits/` |
| métriques au pixel (AUROC, AU-PRO) | `scripts/pixel_shift.py` | `results/pixel/` |
| biais « dans l'échantillon » (CORAL, B2b) | `scripts/insample_check.py` | `results/insample/` |
| B4a autres modèles : PaDiM, Reverse Distillation ; adaptation inspirée de RoDA | `scripts/b4_padim.py`, `scripts/b4_rd.py`, `scripts/baseline_tta.py` | `results/b4/`, `results/rd/`, `results/tta/` |
| contrôles : défauts effacés ? alarme de dérive, recadrage B5 | `scripts/negctl.py`, `scripts/drift_alarm.py`, `scripts/b5_crop.py` | `results/negctl/`, … |
| suivi MLflow | `scripts/log_mlflow.py` (`pip install -e ".[mlops]"`) | `mlflow.db` |
| rapport PDF livrable (Typst, français) | `scripts/make_report_assets.py` puis `typst compile report/typst/main.typ` | `results/report/rapport-lightshift-patchcore-fr.pdf` |
| généralité : VisA et MVTec LOCO (anomalies logiques) | `scripts/generality.py` | `results/generality/` |
| RoDA-BN (adaptation des BatchNorm, Sinkhorn) | `scripts/roda_bn.py` | `results/roda/` |
| B1 une famille à la fois ; B4b adaptateur appris | `scripts/b1_family.py`, `scripts/b4_adapter.py` | `results/b1family/`, `results/b4adapter/` |
| premier pilote (conservé pour mémoire) | `scripts/pilot_shift_eval.py` | `results/pilot/` |
| traçabilité (script, implémentation, version) | `scripts/make_traceability.py` | `docs/TRACABILITE.md` |
| contrôle de reproduction (tierce équipe) | `scripts/repro_check.py` | `results/repro/` |
| soumission MVTec AD 2 | `scripts/build_submission.py` | `results/mad2_submission/` |

## Organisation

```
report/          source du rapport : style.css et parts/*.html (un fichier par section)
src/lightshift/  patchcore.py (extracteur, coreset glouton, score) · b2.py (alignement) · b3.py (conforme) · shift.py · data.py
scripts/         scripts d'expériences et de construction du rapport (ci-dessus)
app/             démo : FastAPI (/health, /metrics, /api/*) + une page HTML en français ; banks/ et static/calib générés par export_banks.py
Dockerfile, docker-compose.yml, .github/workflows/ci.yml   conteneur (API, tableau de bord, MLflow) et intégration continue
                 construction testée : `podman build -t lightshift-patchcore:0.4 --from docker.io/library/python:3.11-slim .` puis `podman run -p 8021:8021 lightshift-patchcore:0.4` (démarrage ≈ 40 s)
docs/            TRACABILITE.md, FICHE_REPRODUCTION.md, hypotheses.md (QR1-QR6 + amendements datés), revue_litterature.md, donnees.md, protocole.md, journal.md, REPRODUCIBILITE.md, repro-gate.md
receipts/        reçus de la validation de reproduction
tests/           22 tests unitaires
```

## Remarques honnêtes

* Le premier pilote (`scripts/pilot_shift_eval.py`) avait deux défauts, conservés dans l'historique volontairement puis corrigés :
  son B2a utilisait des photos « jumelles » propres qu'une usine n'aurait pas, et son B2b multipliait par l'écart-type cible au lieu de
  rééchelonner par σ_ref/σ_cible (issue #3). Les versions corrigées et déployables sont dans `src/lightshift/b2.py` et produisent tous les chiffres actuels.
* Notre PatchCore (`src/lightshift/patchcore.py`) omet l'agrégation 3×3 du papier et la projection de dimension.
  La validation de reproduction a utilisé l'implémentation complète d'anomalib. Les comparaisons se font au sein de notre pipeline.
* Les jeux de test sont petits (20 à 60 images par condition) : lire les moyennes, pas les cellules isolées.
* Les données MVTec sont sous licence CC BY-NC-SA 4.0 : usage pédagogique uniquement. Les images et cartes du test privé ne doivent pas être publiées.

Projet du sujet « LightShift-PatchCore » en 14 semaines (smartex-lab).
