#import "ensa_style.typ": *
#import "generated/tables.typ": *
#import "generated/numbers.typ": N
#import "generated/trace.typ": t-trace, trace-env
#show: report-document
#set text(size: 10pt)
#set par(leading: 0.62em)

#cover(
  "Projet de module",
  "Filière : Ingénierie des Systèmes d'Information et Big Data",
  "Vision par ordinateur et inspection industrielle · S9",
  "LightShift-PatchCore",
  "Détection d'anomalies robuste aux changements d'éclairage, sans réentraînement",
  ("Elwalid ABOULAAKOUL", "Ahmed BENAHMED"),
  ("Pr. Hamid HRIMECH", "Pr. Amina ABOULMIRA"),
  "2026/2027",
)

#pagebreak()
#align(center)[#text(22pt, weight: "bold", fill: ensa-blue)[Résumé]]
#v(0.5cm)

PatchCore détecte les défauts d'une pièce industrielle en comparant les « patchs » d'une image à une mémoire de patchs normaux. Lorsque l'éclairage de l'usine change, les pièces saines paraissent anormales : le *classement* des images reste correct, mais le *seuil de décision* fixé à l'entraînement ne l'est plus. Nous étudions deux corrections qui n'exigent aucun réentraînement : *B3*, un seuil conforme recalculé à partir de quelques photos normales du nouvel éclairage, et *B2*, un alignement des statistiques de caractéristiques. Nous les comparons à une banque augmentée (*B1*), à un adaptateur appris (*B4b*), à d'autres modèles (*B4a* : PaDiM, Reverse Distillation), à un recadrage de l'objet (*B5*) et à une adaptation au test inspirée de la littérature.

#result-box("Résultats principaux", [
  - Sans correction, le seuil source donne #N.van_fpr de fausses alarmes en moyenne sur 15 décalages d'éclairage (AUROC #N.van_auroc).
  - *B3* ramène ce taux à #N.b3_fpr avec seulement 10 photos normales, conformément à la théorie.
  - *B2a* laisse le taux de fausses alarmes presque inchangé mais augmente la détection (gain de TPR : #N.b2a_dtpr points).
  - *B2b* et *CORAL* semblent échouer (#N.b2b_fpr et #N.coral_fpr de fausses alarmes) : le défaut vient de l'ajustement sur les mêmes photos que le seuil. Avec un jeu séparé, CORAL passe de #N.ins_coral à #N.ins_coral_h.
  - La rotation et la perspective détruisent le classement : ni B2 ni B3 ne les réparent.
  - Statut : la reproduction avec anomalib (A) est distinguée du pipeline maison (C) ; aucun score officiel MVTec AD 2 n'existe (paquet conforme au vérificateur seulement) ; la reproduction par une équipe paire n'est pas faite.
])

#toc()

= 1. Contexte et objectifs

== 1.1. Problème

Une caméra d'inspection est réglée pour un éclairage donné. En production, l'éclairage dérive (lampe vieillissante, changement de poste, lumière du jour). Un modèle d'anomalies entraîné uniquement sur des pièces saines est alors confronté à des images dont les statistiques ont changé. Deux effets sont à distinguer : la *perte de classement* (un défaut devient moins bien noté qu'une pièce saine) et la *perte de calibration* (toutes les notes montent, donc le seuil fixe déclenche à tort).

== 1.2. Questions de recherche

Le sujet formule six questions (QR1 à QR6). Nous les avons enregistrées avant les mesures dans `docs/hypotheses.md`, avec des amendements datés lorsqu'une hypothèse a été falsifiée.

#styled-table((1.2cm, 14cm), ("QR", "Question"), text-cols: true, (
  ("QR1", "La dérive des statistiques de caractéristiques prédit-elle la baisse de précision ?"),
  ("QR2", "Le taux de fausses alarmes dépend-il de la prévalence des défauts ? (hypothèse falsifiée)"),
  ("QR3", "B3 garantit-il le taux de fausses alarmes visé ?"),
  ("QR4", "Combien de photos normales du nouvel éclairage faut-il ?"),
  ("QR5", "Quel est le coût en latence ?"),
  ("QR6", "Où sont les limites (éclairage réel, flou, perspective, rotation) ?"),
))

== 1.3. Contributions

#set list(indent: 0.4cm)
- Une implémentation de PatchCore (WRN-50, couches 2 et 3, coreset glouton) et de B1, B2 (a, b, instance, CORAL), B3, avec 22 tests unitaires.
- Une grille complète : 3 catégories, 3 graines, 15 conditions, intervalles de confiance par bootstrap, ablations obligatoires.
- Un biais méthodologique identifié et mesuré : l'ajustement dans l'échantillon (§ 6.4).
- Une vérification sur de vrais éclairages (MVTec AD 2), des limites non photométriques, des métriques au pixel.
- Un déploiement : API FastAPI, démonstrateur en ligne, Docker, intégration continue, suivi MLflow.

= 2. État de l'art

La revue complète est dans `docs/revue_litterature.md`. Nous retenons quatre familles.

- *PatchCore* (Roth et al., 2022) : banque de patchs normaux issus d'un réseau pré-entraîné figé, sous-échantillonnée par coreset ; le score d'une image est la distance maximale de ses patchs à la banque. Sans entraînement, mais sensible aux décalages de distribution.
- *PaDiM* (Defard et al., 2021) : une gaussienne par position spatiale, distance de Mahalanobis.
- *Reverse Distillation* (Deng et Li, 2022) : un décodeur appris reconstruit les caractéristiques d'un encodeur figé ; l'écart est le score d'anomalie.
- *Prédiction conforme* (Vovk ; Angelopoulos et Bates) : seuil dont le taux de fausses alarmes est garanti sous échangeabilité.
- *Adaptation au test* : RoDA (Liao et al., arXiv 2503.14910) adapte les paramètres affines de normalisation avec une perte de transport optimal. Notre comparaison est une version simplifiée et inspirée, non une reproduction (§ 7.3).

Les benchmarks visés sont MVTec AD (Bergmann et al., 2019) et MVTec AD 2, qui contient de vrais changements d'éclairage.

= 3. Données et protocole

Les détails figurent dans `docs/donnees.md` et `docs/protocole.md`. Les hyperparamètres sont fixés a priori : couches 2 et 3, résolution 256, coreset 25 %, α = 0,1.

#styled-table((3cm, 5.2cm, 7.5cm), ("Jeu", "Contenu utilisé", "Usage"), text-cols: true, (
  ("MVTec AD", "bottle, hazelnut, leather", "Décalages synthétiques (gamma, luminosité, contraste, température de couleur, ombrage)"),
  ("MVTec AD 2", "can, vial, sheet_metal (éclairages réels)", "Vérification sur de vraies conditions (sur-/sous-exposé, shift_1, shift_2)"),
  ("Séparation", "banque / calibration / réserve / test", "Aucune photo n'est partagée entre ces rôles ; les photos de calibration B3 viennent de la réserve cible"),
))

*Décalages synthétiques.* Cinq familles à quatre niveaux de sévérité ; la grille utilise le niveau 3. *Métriques* : AUROC (classement), AP, F1, taux de fausses alarmes (FPR) et de détection (TPR) à un seuil donné, AUROC pixel et AU-PRO (limite de FPR 0,3). *Incertitude* : intervalle de confiance à 95 % par bootstrap apparié sur les images de test (300 rééchantillonnages). Ces intervalles *n'incluent pas* la variance entre graines ; celle-ci est rapportée séparément.

== 3.1. Implémentations : à quelle version correspond chaque chiffre

Trois implémentations coexistent dans le dépôt ; chaque résultat de ce rapport est rattaché à l'une d'elles (matrice complète en annexe B et dans `docs/TRACABILITE.md`).

#styled-table((0.8cm, 6.2cm, 8.7cm), ("Code", "Implémentation", "Utilisée pour"), text-cols: true, (
  ("A", "anomalib 2.5.0, PatchCore complet", "Reproduction (jalon GO/NO-GO 1) et ajustements sur AD 2 `test_public`."),
  ("B", "Pipeline du pilote (`pilot_shift_eval.py`) : coreset à pas régulier", "Paquet de soumission MVTec AD 2 et pilote de novembre (remplacé)."),
  ("C", "Pipeline maison `src/lightshift/` : coreset glouton (k-center)", "Toutes les expériences de décalage, la grille, les ablations, les contrôles, le démonstrateur."),
  ("D", "Modules anomalib 2.5.0 de Reverse Distillation, entraînés ici", "B4a : Reverse Distillation."),
))

Le pipeline maison (C) *n'est pas* le PatchCore publié : il omet l'agrégation locale 3×3 des caractéristiques, la réduction de la dimension des patchs à 1 024 (nous gardons 1 536) et la repondération du score par les voisins ; le score est la distance au plus proche voisin. Conformément au sujet (« utiliser une implémentation de référence pour vérifier, puis réécrire le scoring »), A valide la reproduction (AUROC image de 1,000 sur bottle, hazelnut et leather, comme le papier ; AUROC pixel à moins d'un point) et C n'est comparé qu'à lui-même : ses chiffres ne se comparent pas à la décimale à ceux du papier. Le paquet de soumission AD 2 (B) n'a pas été reconstruit avec C. Environnement : #trace-env

== 3.2. MVTec AD 2 : protocole et statut de la soumission

Les études locales utilisent `can`, `vial` et `sheet_metal` ; les photos de calibration de B3 viennent de `test_public/good` du même éclairage et sont exclues de l'évaluation, avec 20 à 60 images par condition (petits effectifs) et une graine. Le paquet de soumission (implémentation B) couvre 8 catégories sur `test_private` et `test_private_mixed` : cartes d'anomalie au format `.tiff` et masques binaires, dont le seuil vient de B3 sur les images normales de validation pour les catégories ajustées, et de la moyenne + 3σ des scores de validation ailleurs. Le vérificateur officiel répond « All checks successful » (8/8) : cela contrôle le *format et l'exhaustivité*, pas la précision. *Aucun score officiel n'existe* : l'envoi au serveur est une étape manuelle et aucun retour n'est consigné dans le dépôt. Les AUROC cités pour AD 2 sont des mesures locales sur `test_public`, et non des résultats du serveur (AU-PRO0.05 et SegF1 officiels inconnus).

= 4. Méthodes

== 4.1. PatchCore

Les couches 2 et 3 d'un WideResNet-50 donnent 256 patchs de dimension 1 536 par image, normalisés en L2. Un coreset glouton (k-center, sur une projection à 128 dimensions) garde 25 % des patchs. Le score d'une image est le maximum, sur ses patchs, de la distance minimale à la banque.

== 4.2. B3 : seuil conforme

Avec $n$ photos normales du nouvel éclairage, le seuil est le $k$-ième plus petit score avec $k = ceil((n+1)(1-alpha))$. Le sujet écrit « $k$-ième plus grand » : c'est une coquille, nous l'avons relevée dans le journal. Sous échangeabilité, le taux de fausses alarmes réalisé suit une loi Bêta$(n+1-k, k)$ ; son espérance est $(n+1-k)/(n+1)$. Il faut $n >= 9$ pour $alpha = 0,1$.

== 4.3. B2 : alignement des statistiques

Les caractéristiques cibles sont ramenées vers les statistiques de la banque, calculées par canal sur des photos normales cibles.

#styled-table((3.2cm, 12.5cm), ("Variante", "Transformation"), text-cols: true, (
  ("B2a", "Translation des moyennes par canal."),
  ("B2b", "Moyenne puis rapport des écarts-types σ_réf / σ_cible (la version initiale multipliait par σ_cible : issue #3, corrigée)."),
  ("B2-instance", "Statistiques calculées image par image : aucune photo cible nécessaire."),
  ("B2-CORAL", "Alignement de covariance avec rétrécissement de 0,1 : T = C_cible^(-1/2) C_réf^(1/2)."),
))

== 4.4. B1 : banque augmentée à mémoire égale

La moitié des images de la banque est décalée par une famille et une sévérité aléatoires avant extraction ; la taille de la banque reste identique (même fraction de coreset). C'est une correction *à l'entraînement*, par opposition à B2 et B3 qui agissent au déploiement.

== 4.5. B4b : adaptateur appris (sujet)

Un adaptateur résiduel $f + W f$ (initialisé à zéro, rang 64, 256 ou plein, avec une variante à deux couches) est entraîné sur les caractéristiques figées avec une perte contrastive (InfoNCE) entre deux versions photométriques du même patch. Il n'utilise aucune donnée cible.

= 5. Mise en œuvre et déploiement

#styled-table((4cm, 11.7cm), ("Élément", "Réalisation"), text-cols: true, (
  ("Code", "`src/lightshift/` : patchcore.py, b2.py, b3.py, padim.py, shift.py, corrupt.py ; scripts d'expériences dans `scripts/`."),
  ("Tests", "22 tests unitaires (conformité, générateur de décalages, B2, noyau PatchCore, endpoints, AU-PRO) ; CI GitHub Actions."),
  ("API", "FastAPI : `/api/*`, `/health` (état et banques manquantes), `/metrics` (compteurs et latences)."),
  ("Démonstrateur", "https://lightshift.elwalid.dev (interface en français) ; page de test Streamlit sous `/test/`."),
  ("Conteneurs", "Dockerfile et docker-compose (api, tableau de bord, mlflow). L'image (2,4 Go) a été construite avec Podman, testée (`/health` répond après le chargement des banques) mais non publiée sur un registre."),
  ("Suivi", "MLflow (SQLite) : 27 exécutions journalisées par `scripts/log_mlflow.py`."),
  ("Reproductibilité", "`docs/REPRODUCIBILITE.md` ; un clone propre du dépôt passe les 22 tests."),
))

Latence (QR5) : le rapport p95 « avec correction / sans » est de #N.qr5_gpu sur GPU et #N.qr5_cpu sur CPU. Les mesures CPU ont été faites sur une machine partagée très chargée : elles ne sont pas fiables en valeur absolue. Le calcul de B3 à k = 10 prend #N.cal_gpu s sur GPU.

== 5.1. Captures du démonstrateur

Captures prises sur le démonstrateur en ligne (https://lightshift.elwalid.dev, 13 décembre 2026) : hazelnut, luminosité de sévérité 5, k = 10 photos de calibration. Sur une noisette *saine*, le seuil d'origine déclenche une fausse alarme (0,792 contre un seuil de 0,534) ; B3 (seuil 0,805) et B2+B3 (0,580 contre 0,613) la classent normale.

#figure(image("figures/app_good.png", width: 66%), caption: figure-caption([Démonstrateur : pièce saine sous éclairage décalé. Vanilla : fausse alarme ; B3 et B2+B3 : normal.]))

Sur une noisette *défectueuse* dans les mêmes conditions, les trois méthodes signalent une anomalie : la recalibration ne masque pas le défaut (score 0,835 contre un seuil B3 de 0,805).

#figure(image("figures/app_defect.png", width: 80%), caption: figure-caption([Démonstrateur : pièce défectueuse, mêmes réglages. Les trois méthodes détectent l'anomalie.]))

= 6. Résultats principaux

== 6.1. Grille complète

#figure(image("figures/fpr_methods.png", width: 88%), caption: figure-caption([Taux de fausses alarmes moyen sur 15 conditions décalées (3 catégories × 3 graines). En rouge : seuil appris à la source ; en bleu : seuil B3 avec k = 10.]))

#figure(t-main, caption: figure-caption([Grille principale. AUROC avec IC bootstrap à 95 % ; FPR et TPR en moyenne ; dernière colonne : écart-type du FPR entre les 3 graines.]))

Le seuil source donne #N.van_fpr de fausses alarmes malgré un AUROC de #N.van_auroc : le classement résiste, la calibration non. B3 corrige presque entièrement ce défaut. L'écart-type entre graines du FPR du seuil source est de #N.seed_sd_fpr : les intervalles ci-dessus, qui n'incluent pas cette variance, sous-estiment l'incertitude totale pour les lignes au seuil source.

#figure(t-pair, caption: figure-caption([Différences appariées par rapport à « B3 seul » (points de pourcentage, IC bootstrap à 95 %).]))

*Lecture.* B2a modifie peu le taux de fausses alarmes (#N.b2a_dfpr point) mais augmente la détection (#N.b2a_dtpr) et l'AUROC (#N.b2a_dauroc) : il répare le classement là où il est abîmé. L'alignement par instance, sans aucune photo cible, ramène le FPR du seuil source de #N.van_fpr à #N.inst_src.


== 6.2. Combien de photos normales faut-il ? (QR3 et QR4)

#figure(image("figures/ncurve.png", width: 70%), caption: figure-caption([Fausses alarmes en fonction du nombre k de photos de calibration, comparées à la théorie.]))

Le taux mesuré suit la courbe théorique $(n+1-k)/(n+1)$ : B3 tient sa garantie, et le gain se produit pour l'essentiel avec peu de photos (k ≤ 10).

== 6.3. Ablations obligatoires


Les tableaux des ablations (couches, taille du coreset avec et sans B1) sont en annexe A. La couche 3 seule est meilleure que la couche 2 seule ; l'utilisation des deux reste la meilleure option. Un coreset de 1 % coûte de la précision (AUROC 0,979 contre 0,994 à 25 %) ; B1 la restitue à mémoire égale (1,000), mais sur des familles de décalage identiques à celles de l'augmentation, donc de façon optimiste (§ 6.5).

== 6.4. Un biais d'ajustement dans l'échantillon

Un alignement flexible ajusté sur $k$ photos rend ces photos anormalement « normales ». Si ces mêmes photos fixent le seuil B3, le seuil est trop bas pour les nouvelles photos : les scores de calibration ne sont plus échangeables avec ceux du test, et la garantie de B3 ne tient plus. Ce contrôle n'était pas enregistré à l'avance.

#figure(t-ins, caption: figure-caption([Fausses alarmes selon que le seuil est posé sur les photos qui ont servi à l'ajustement ou sur 10 autres photos (3 catégories, décalages brightness/shading/color_temp, sévérité 3).]))

CORAL passe de #N.ins_coral à #N.ins_coral_h, et B2b de #N.ins_b2b à #N.ins_b2b_h, avec un jeu de calibration séparé. Il faut donc séparer les photos d'ajustement de celles du seuil (validation croisée), ce qui demande de l'ordre de $2k$ photos.

== 6.5. B1 : une famille d'augmentation à la fois


Le tableau de la famille d'augmentation contre la famille de test est en annexe A. Le gain de B1 se concentre sur les familles vues à l'entraînement (diagonale : #N.b1fam_diag) et s'atténue sur les familles non vues (hors diagonale : #N.b1fam_off, contre #N.b1fam_plain pour la banque simple). B1 est donc proche d'un oracle sur les familles vues et ne généralise pas à des familles absentes de l'augmentation.

= 7. Autres modèles et méthodes

#figure(t-models, caption: figure-caption([Comparaison de modèles et de méthodes sur les conditions décalées de sévérité 3.]))

== 7.1. B4a : PaDiM et Reverse Distillation

PaDiM, moins précis que PatchCore (AUROC 0,926 contre 0,998 dans ces conditions), présente le même défaut de calibration (29 % de fausses alarmes au seuil source) ; B3 le ramène à 9 %, au prix d'une détection plus faible (80 %). Reverse Distillation (modèle appris, 100 époques par catégorie, AUROC propre de 1,000) est plus robuste aux décalages de gamma, luminosité, contraste et température de couleur, mais s'effondre sous l'ombrage directionnel (92 % de fausses alarmes au seuil source) ; B3 le répare, avec un taux plus variable d'une catégorie à l'autre. L'échec du seuil n'est donc pas propre aux modèles à banque mémoire, mais son ampleur dépend du modèle et de la famille. Une étude de sensibilité sur le nombre d'époques (30, 100, 200) ne change pas ces conclusions (Tableau suivant) : l'effondrement sous l'ombrage (92 à 100 % de fausses alarmes) subsiste, et le FPR après B3 reste entre 9 % et 15 %. Les autres hyperparamètres (taux d'apprentissage, couches) n'ont pas été explorés.

#figure(t-rdsens, caption: figure-caption([Reverse Distillation : sensibilité au nombre d'époques (moyennes sur les trois catégories).]))

== 7.2. B4b : adaptateur appris du sujet

#figure(t-adapter, caption: figure-caption([Adaptateur résiduel contrastif : ablation de la taille et de la profondeur (seed 0).]))

Le graphique correspondant est en annexe A. L'adaptateur de rang plein ramène le FPR au seuil source de 36 % à 13 % et celui de rang 256 à 22 % ; le rang 64 n'apporte rien (41 %). En revanche l'AUROC ne s'améliore pas (0,996 à 0,997 contre 0,998 sans adaptateur) et la détection avec B3 baisse pour le rang plein (94 % contre 98 %). L'adaptateur déplace donc surtout le seuil, pas le classement ; B3 reste plus efficace et plus simple. Résultat sur une seule graine, sans intervalle de confiance.

== 7.3. Adaptation au test inspirée de RoDA

Deux comparaisons avec RoDA (Liao et al., arXiv 2503.14910) sont rapportées. La première, simplifiée, adapte une transformation affine par canal des caractéristiques figées. La seconde, plus proche du papier, adapte les paramètres affines des couches de normalisation (BatchNorm) *à l'intérieur* du réseau en minimisant une distance de Sinkhorn entre les patchs cibles et la banque mémoire (k = 10 photos, 30 pas d'Adam, hyperparamètres fixés a priori et jamais réglés sur le test).

#figure(t-roda, caption: figure-caption([Comparaison avec des méthodes d'adaptation au test (mêmes conditions pour toutes les lignes).]))

L'adaptation des BatchNorm ramène le FPR au seuil source de 36 % à 20 %, et à moins de 7 % pour le gamma, la luminosité, le contraste et la température de couleur, mais elle ne répare pas l'ombrage directionnel (84 % de fausses alarmes), que B3 ou B2a corrigent. *Limites* : le papier adapte sur 20 % du jeu de test décalé alors que nous n'utilisons que 10 photos ; ses hyperparamètres ne sont pas publiés ; notre PatchCore omet l'agrégation 3×3. Il s'agit donc d'une réimplémentation fidèle dans l'esprit mais non vérifiée contre les chiffres du papier ; une graine, sévérité 3.

= 8. Limites et robustesse

== 8.1. Éclairage réel (MVTec AD 2)

#figure(image("figures/real_light.png", width: 92%), caption: figure-caption([Éclairages réels : fausses alarmes au seuil source et avec B3.]))
#figure(t-q6, caption: figure-caption([MVTec AD 2 : moyennes sur les conditions autres que « regular ».]))

Sur vial, les sur- et sous-expositions donnent 80 à 100 % de fausses alarmes au seuil source ; B3 les ramène près de la cible. *Nous ne pouvons pas conclure que B2 aide sur l'éclairage réel* : l'effet sur l'AUROC est nul ou légèrement négatif, et le test dispose de peu de photos par condition. La catégorie can reste au hasard (défauts très petits pour une cellule de 256 px).

== 8.2. Perturbations non photométriques

#figure(image("figures/limits.png", width: 78%), caption: figure-caption([AUROC et TPR sous flou, perspective et rotation.]))

Le flou ne dégrade pas le classement mais fait monter les fausses alarmes du seuil source ; B3 les corrige. La rotation et la perspective détruisent le classement (AUROC de 0,82 pour la rotation) ; B3 ramène les fausses alarmes à la cible mais au prix de la détection, et B2a ne répare pas le classement. La prédiction du sujet est confirmée. Les anomalies logiques sont étudiées au § 8.5.

== 8.3. Contamination de la calibration


À k = 10, le seuil est le score maximum : une seule photo défectueuse dans la calibration fait chuter la détection (de 91 % à 52 %). La falaise apparaît dès que le nombre de photos défectueuses dépasse $n - k$ (pour n = 50, au-delà de 4). En production, la calibration doit être contrôlée par un opérateur.

== 8.4. Métriques au pixel


Seul l'ombrage directionnel détériore la localisation (AU-PRO de 0,923 à 0,768) ; B2a en récupère l'essentiel. Les autres familles ont peu d'effet au pixel.

== 8.5. Généralité : VisA et anomalies logiques (MVTec LOCO)

Le sujet prévoit VisA (facultatif) et nomme les anomalies logiques parmi les limites attendues (QR6). Nous avons appliqué le même protocole à 4 catégories de VisA (candle, capsules, macaroni1, pcb1) et à 3 catégories de MVTec LOCO (breakfast_box, juice_bottle, pushpins), avec 2 graines, 5 familles de décalage à la sévérité 3, k = 10 et au plus 300 images normales d'entraînement par catégorie. Les anomalies de LOCO sont séparées en *structurelles* (objet abîmé) et *logiques* (mauvais nombre ou mauvaise disposition d'objets valides).

#figure(t-gen, caption: figure-caption([VisA et MVTec LOCO : moyennes sur les 5 familles de décalage (« propre » : sans décalage).]))
#figure(t-loco, caption: figure-caption([MVTec LOCO : AUROC séparé pour les anomalies logiques et structurelles.]))

Le constat sur le seuil se reproduit : au seuil source, 13 à 56 % de fausses alarmes sous décalage selon la catégorie, et B3 les ramène à 3–12 %. En revanche, notre PatchCore (résolution 256, sans agrégation 3×3) classe ces jeux bien moins bien que MVTec AD (AUROC propre de 0,68 à 0,88) ; la détection après B3 est donc faible (10 à 56 %) : un seuil bien calibré ne peut pas compenser un classement médiocre. B2a apporte un gain d'AUROC visible seulement pour juice_bottle (0,74 → 0,79) et candle (0,81 → 0,82), nul ailleurs. Pour les anomalies logiques, l'AUROC n'est pas systématiquement inférieur à celui des anomalies structurelles (breakfast_box : 0,71 contre 0,80 ; juice_bottle et pushpins : écarts faibles et de signes opposés). Ce résultat ne prouve pas que PatchCore sait détecter les anomalies logiques : avec un classement aussi faible, les deux types sont mal détectés. Aucune de ces catégories n'a été réglée spécifiquement.

= 9. Contrôles complémentaires

== 9.1. Les défauts sont-ils effacés ? (contrôle négatif)

Un alignement de moyenne trop agressif pourrait « normaliser » un défaut de couleur. Nous avons testé des défauts synthétiques de décoloration ; le tableau compare l'AUROC avec et sans alignement (tableau en annexe A). Résultat : B2a ne réduit jamais l'AUROC (écart pire cas de 0,0 point) et la détection avec B3 reste de 87 à 100 % ; B2b peut effacer une partie d'un défaut de couleur (leather / color : −4,8 points d'AUROC dans le pire cas), ce qui est cohérent avec son ajustement des écarts-types.


== 9.2. Alarme de dérive

Peut-on détecter automatiquement qu'un décalage est nocif ? Nous testons deux règles fondées sur la dérive des statistiques de canal par rapport au bruit nul (tableau en annexe A). La règle A détecte 11/11, 6/6 et 17/21 des conditions nocives mais n'épargne que 3/14, 12/19 et 4/4 des conditions inoffensives ; la règle B détecte toutes les conditions nocives mais n'épargne presque aucune condition inoffensive (0/14, 1/19, 0/4) : elle revient à alerter presque tout le temps. L'AUROC de la dérive comme prédicteur de nuisance est de 0,92 à 1,00 selon la catégorie : la dérive est un bon signal de classement, mais aucun des deux seuils d'alerte testés n'est satisfaisant seul.


== 9.3. Recadrage de l'objet (B5)

Le recadrage automatique de l'objet, qui conserve 83 à 96 % de la surface, n'améliore pas l'AUROC de façon systématique : can reste au hasard (0,47 à 0,49) et vial varie de −2 à +2,5 points selon la taille. La résolution 512 n'aide pas non plus (tableau en annexe A).


= 10. Discussion et limites honnêtes

#result-box("À retenir", [
  - Le problème principal n'est pas le classement mais le seuil : B3, peu coûteux (10 photos normales), le résout.
  - B2a est un complément utile quand les scores sont abîmés (luminosité, ombrage) ; B2b et CORAL demandent un jeu séparé pour fixer le seuil.
  - B1 est un oracle sur les familles vues et ne généralise pas.
  - Aucune de ces corrections ne répare la rotation ni la perspective.
])

*Jalons du sujet.*

#styled-table((6.2cm, 2.3cm, 7.2cm), ("Jalon", "État", "Commentaire"), text-cols: true, (
  ("GO/NO-GO 1 : PatchCore reproduit à ± 1 point", "Atteint", "Implémentation A, 3 catégories (AUROC image 1,000 ; pixel à moins d'un point)."),
  ("GO/NO-GO 2 : au moins une brique améliore", "Atteint", "B3 (34 % → 8 % de fausses alarmes) et B2a (+2,8 points de détection)."),
  ("Validation externe MVTec AD 2", "Partiel", "Paquet conforme (8/8), aucun score serveur ; études locales sur `test_public`."),
  ("GO/NO-GO 3 : reproduction par une équipe paire", "Non fait", "Fiche et script fournis (`docs/FICHE_REPRODUCTION.md`, `scripts/repro_check.py`)."),
))

*Ce qui n'a pas été fait ou reste fragile.*
- L'image Docker a été construite et testée (Podman, stockage sur un disque secondaire) : `/health` répond. Elle n'est pas publiée sur un registre.
- Les intervalles de confiance excluent la variance entre graines ; nous rapportons l'écart-type entre graines séparément.
- Le bénéfice de B2 sur l'éclairage réel de MVTec AD 2 n'est pas démontré.
- La comparaison avec RoDA est une réimplémentation non vérifiée contre les chiffres du papier (§ 7.3).
- VisA et MVTec LOCO ont été testés sur peu de catégories (4 et 3), avec 2 graines et au plus 300 images d'entraînement par catégorie ; le classement de notre PatchCore y reste médiocre.
- Les latences CPU ont été mesurées sur une machine chargée.
- La reproduction par une équipe tierce (jalon GO/NO-GO 3) n'a pas été faite : seul un clone propre exécuté par nous (22 tests) a été vérifié.
- Le paquet AD 2 utilise le pipeline B, pas le pipeline final C, et n'a aucun score officiel.
- Aucune variante n'a été ajoutée au détriment de ces clôtures ; les études VisA, LOCO et RoDA sont des compléments facultatifs.
- Les défauts de test de MVTec AD ne sont pas appariés en couleur avec les décalages ; un test à défauts de couleur appariée n'a pas été construit.

= 11. Conclusion

Un modèle d'anomalies à banque mémoire garde un bon classement sous changement d'éclairage, mais son seuil fixe est invalide. Un seuil conforme recalculé sur dix photos normales du nouvel éclairage suffit à restaurer le taux de fausses alarmes visé, sans réentraînement. L'alignement de statistiques améliore la détection quand les scores sont abîmés, à condition de ne pas réutiliser les photos d'ajustement pour le seuil. Les perturbations géométriques restent hors de portée de ces méthodes.

#pagebreak()
= Annexe A. Tableaux et figures détaillés

Les tableaux ci-dessous détaillent les résultats résumés dans le texte (§ 6 à 9).

#figure(t-cat, caption: figure-caption([Par catégorie : AUROC / FPR / TPR.]))
#figure(t-b1fam, caption: figure-caption([FPR au seuil source selon la famille utilisée pour construire la banque (lignes) et la famille du test (colonnes), sévérité 3, 2 graines.]))
#figure(t-lim, caption: figure-caption([Perturbations géométriques et de netteté (3 catégories, sévérités 2 à 4).]))
#figure(t-con10, caption: figure-caption([Calibration de k = 10 photos.]))
#figure(t-con50, caption: figure-caption([Calibration de k = 50 photos.]))
#figure(t-pix, caption: figure-caption([Cartes de distances 16×16 sur-échantillonnées à 256 et lissées (gaussienne, σ = 4) ; AU-PRO jusqu'à un FPR de 0,3.]))
#figure(t-neg, caption: figure-caption([AUROC avec et sans alignement, par type de défaut ; « pire écart » : la plus grande baisse parmi les décalages.]))
#figure(t-alarm, caption: figure-caption([Règles d'alarme de dérive : conditions nocives détectées et conditions inoffensives épargnées.]))
#figure(t-b5, caption: figure-caption([Effet du recadrage sur l'AUROC et la surface conservée.]))
#figure(image("figures/drift.png", width: 62%), caption: figure-caption([Dérive des statistiques de canal et fausses alarmes au seuil source.]))
#figure(image("figures/contamination.png", width: 62%), caption: figure-caption([Défauts détectés en fonction du nombre de photos défectueuses dans la calibration.]))


#figure(t-layers, caption: figure-caption([Ablation des couches (coreset 25 %).]))
#figure(t-coreset, caption: figure-caption([Ablation de la taille du coreset, avec et sans B1.]))
#figure(image("figures/b1family.png", width: 70%), caption: figure-caption([Même résultat en carte de chaleur.]))
#figure(image("figures/adapter.png", width: 70%), caption: figure-caption([Fausses alarmes avec et sans adaptateur.]))

#pagebreak()
= Annexe B. Traçabilité des résultats

#figure(t-trace, caption: figure-caption([Chaque résultat : script, implémentation (A à D, § 3.1), données et effectifs, graines, dernier commit du dossier de résultats.]))

= Annexe C. Dépôt et reproduction

Code, données de résultats, documentation et instructions : https://github.com/aboulaakoul-Elwalid/lightshift-patchcore. Démonstrateur : https://lightshift.elwalid.dev. Les jeux de données MVTec (licence CC BY-NC-SA 4.0) ne sont pas redistribués. La procédure complète est dans `docs/REPRODUCIBILITE.md` ; la fiche pour une équipe paire est `docs/FICHE_REPRODUCTION.md`.

= Références

- Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022.
- Defard et al., « PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization », 2021.
- Deng et Li, « Anomaly Detection via Reverse Distillation from One-Class Embedding », CVPR 2022.
- Bergmann et al., « MVTec AD », CVPR 2019.
- Heckler-Kram et al., « The MVTec AD 2 Dataset », arXiv:2503.21622, 2025.
- Liao et al., RoDA, arXiv 2503.14910.
- Angelopoulos et Bates, « A Gentle Introduction to Conformal Prediction », 2021.
- Sun et Saenko, « Deep CORAL », 2016.
