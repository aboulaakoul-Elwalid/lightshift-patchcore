# Documentation des données

| jeu | usage | contenu utilisé | licence |
|---|---|---|---|
| MVTec AD (bottle, hazelnut, leather) | étude contrôlée (décalages synthétiques) | `train/good` (découpé), `test/good`, `test/<défaut>` | CC BY-NC-SA 4.0 |
| MVTec AD 2 (can, vial, sheet_metal) | validation externe, éclairage réel | `train/good`, `validation/good`, `test_public` (le nom de fichier encode l'éclairage) | CC BY-NC-SA 4.0 |
| MVTec AD 2 `test_private` | soumission (envoi manuel par le propriétaire) | non évalué localement | idem, **ne pas publier** |

## Découpage (MVTec AD, par catégorie et par graine)

`train/good` est permuté avec la graine `s` : 60 % **banque mémoire** (et moments de référence), 10 % **calibration source**
(seuil source, éclairage de référence), 30 % **réservoir cible** (source des k photos normales du nouvel éclairage, B2 et B3).
Les images de test (`test/good`, `test/<défaut>`) ne servent qu'à mesurer. Aucune image ne passe d'un groupe à l'autre ;
les k photos cibles ne sont jamais évaluées. Les hyperparamètres (voir `docs/protocole.md`) sont fixés avant les expériences.

## Décalages synthétiques (`src/lightshift/shift.py`)

Cinq familles (gamma, luminosité, contraste, température de couleur, ombrage directionnel), niveaux de sévérité 1 à 5 aux paramètres
fixés à l'avance, graine fixe. Les évaluations principales utilisent les sévérités 2, 3 et 4.

## Effectifs des jeux de test

| catégorie | train/good | test/good | test/défauts |
|---|---|---|---|
| bottle | 209 | 20 | 63 |
| hazelnut | 391 | 40 | 70 |
| leather | 245 | 32 | 92 |

Jeux de test **riches en défauts** (60 à 76 % de défectueux) : c'est pourquoi le F1 masque les fausses alarmes (voir QR2).

## Données non utilisées

VisA (facultatif dans le sujet) et les anomalies logiques de MVTec LOCO ne sont pas utilisées. Les jeux ne sont pas dans le dépôt.
