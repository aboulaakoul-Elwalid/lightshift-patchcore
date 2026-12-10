# Revue de littérature ciblée

Cette revue se limite à ce qui sert directement les questions de recherche QR1 à QR6. Les détails bibliographiques
sont ceux du sujet ou de la mémoire des auteurs : **à vérifier avant publication** (notamment les numéros de pages).

## 1. Détection d'anomalies industrielles par banque mémoire

* **PatchCore** (Roth et al., CVPR 2022). Les images normales sont décrites par des caractéristiques de patchs
  (couches intermédiaires d'un réseau pré-entraîné, ici WideResNet-50, couches 2 et 3), réduites par un sous-échantillonnage
  glouton « k-center » (coreset). Le score d'une image est la plus grande distance d'un patch au plus proche voisin de la banque.
  Pas d'entraînement. C'est notre référence (« vanilla »). Notre implémentation (`src/lightshift/patchcore.py`) omet l'agrégation
  3×3 du papier et la projection en dimension réduite ; la validation de reproduction (`receipts/`) utilise anomalib.
* **PaDiM** (Defard et al., 2020). Même type de caractéristiques mais modèle paramétrique : une gaussienne par position
  (moyenne, covariance), score de Mahalanobis. Nous l'utilisons comme second modèle de décision (`src/lightshift/padim.py`).
* **Reverse Distillation** (Deng & Li, CVPR 2022) et **EfficientAD** (Batzner et al., WACV 2024) : modèles appris, cités par le sujet
  comme « modèle de nature différente ». Voir `docs/journal.md` pour ce qui a été exécuté.

## 2. Jeux de données et robustesse aux conditions d'acquisition

* **MVTec AD** (Bergmann et al., CVPR 2019) : 15 catégories, images d'entraînement normales, test avec défauts annotés. Quasi saturé
  (AUROC image ≈ 1,0 pour PatchCore), d'où l'intérêt de se placer sous décalage.
* **MVTec AD 2** (Heckler-Kram et al., 2025–2026, arXiv 2503.21622) : captures sous plusieurs éclairages (régulier, sur-exposé,
  sous-exposé, `shift_1` à `shift_4`) avec défauts très petits. Les auteurs montrent que les méthodes classiques se dégradent fortement.
  Nous l'utilisons comme validation externe (QR6, éclairage réel).
* **MVTec-C / benchmarks de corruptions** : étude de robustesse de plusieurs détecteurs aux corruptions d'image. Référence à retrouver
  (J. Univ. Sci. Tech. China, 2022, d'après le sujet).
* **« Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift »** (arXiv 2503.14910) : méthode d'alignement de
  distribution pour la détection d'anomalies sous décalage ; c'est la comparaison « littérature récente » demandée par le sujet.
  Voir `docs/journal.md` pour le statut de cette comparaison.

## 3. Alignement des statistiques de caractéristiques

* **AdaBN** (Li et al., 2016) : remplacer les statistiques de normalisation (moyenne, variance par canal) par celles du domaine cible.
  Notre B2a (moyenne) et B2b (moyenne + écart-type) en sont la version « hors réseau », appliquée aux caractéristiques gelées.
* **Normalisation d'instance** (Ulyanov et al., 2016) : statistiques par image, sans donnée cible. C'est la variante (b) du sujet.
* **Deep CORAL** (Sun & Saenko, 2016) : alignement des matrices de covariance source et cible. C'est la variante (c) du sujet ;
  nous la régularisons par rétrécissement (shrinkage 0,1) car 10 images donnent environ 2 560 patchs pour 1 536 canaux.

## 4. Prédiction conforme

* **Split conformal** (Vovk et al. ; introduction : Angelopoulos & Bates, 2021). Avec n scores de calibration échangeables et le seuil
  égal au ⌈(n+1)(1−α)⌉-ième plus **petit** score, la probabilité qu'un nouveau score normal dépasse le seuil est au plus α. Sa distribution
  exacte, sur les calibrations, est Beta(n+1−k, k). Le sujet écrit « plus grand » : c'est une coquille que nous avons corrigée (`b3.py`).
* **Détection d'anomalies conforme** (Bates et al., 2023) : contrôle du taux de faux positifs par p-valeurs conformes ; c'est exactement B3.
  Hypothèse clé : l'échangeabilité entre photos de calibration et pièces de test (éclairage stable après calibration).

## 5. Positionnement

AdaBN et la prédiction conforme existent chacun depuis longtemps. L'apport possible de ce projet est leur combinaison sans réentraînement
pour PatchCore, une évaluation **séparant** le problème de classement (AUROC) du problème de calibration (taux de fausses alarmes à seuil fixe),
l'étude du nombre de photos nécessaires (courbe en n), et des résultats négatifs documentés (B2 non démontré sur l'éclairage réel d'AD 2).
Nous ne revendiquons pas de nouveauté méthodologique forte.
