# Protocole, hyperparamètres et contrôle des fuites

## Hyperparamètres fixés a priori (jamais réglés sur le test)

| paramètre | valeur | origine |
|---|---|---|
| couches | WideResNet-50, couches 2 + 3 | PatchCore (référence), ablation en `docs/journal.md` |
| résolution | 256 px | reproduction anomalib |
| coreset | 25 % (ablation 1 % et 10 %) | PatchCore, ablation |
| projection du coreset | 128 dimensions aléatoires | usage courant |
| α (conforme) | 0,1 | choix a priori, unique |
| k (photos cibles) | 10 (courbe en n : 0, 5, 10, 25, 50) | pilote |
| rétrécissement CORAL | 0,1 | fixé avant exécution ; **non réglé** (pas de jeu de validation de décalages séparé) |
| sévérités évaluées | 2, 3, 4 (1 et 5 en étude de dérive) | pilote |

Le sujet demande de régler les hyperparamètres sur des décalages synthétiques de « validation ». Nous n'avons réglé **aucun** paramètre : tous
sont fixés a priori, ce qui évite la fuite mais signifie aussi que CORAL (le plus sensible) n'a pas été optimisé.

## Contrôle des fuites (liste du sujet, §5)

* Photos cibles de calibration prises dans le test : **non** (réservoir cible issu de `train/good`, jamais évalué ; sur AD 2 les k photos sont exclues de l'évaluation).
* Seuil réglé sur le test : **non** (seuil source = calibration source ; seuil B3 = k photos cibles).
* Coreset construit après découpage : **oui, après** (la banque n'utilise que les 60 % « banque »).
* Comparaison à budget égal : B1 utilise le même nombre d'images et la même fraction de coreset que le vanilla (même taille de banque).
* Échangeabilité de B3 : discutée en `report/` (partie C) ; sur AD 2 les photos de calibration viennent de `test_public/good` du même éclairage, ce qui est une évaluation de la méthode et non une règle de la soumission.
* Résultats défavorables rapportés : oui (QR2 réfutée, B2 non démontré sur AD 2, B5 sans gain).

## Trois implémentations : à quelle version correspond chaque chiffre

| code | implémentation | utilisée pour |
|---|---|---|
| A | anomalib 2.5.0, PatchCore complet | reproduction GO/NO-GO 1 (`receipts/`), ajustements AD 2 sur `test_public` |
| B | pipeline du pilote `scripts/pilot_shift_eval.py` : coreset à pas régulier (pas de k-center) ; seuils B3 / moyenne + 3σ | **paquet de soumission AD 2** (`scripts/build_submission.py`) et pilote de novembre (remplacé) |
| C | pipeline maison `src/lightshift/` : coreset glouton k-center | toutes les expériences de décalage, la grille, les ablations, le démonstrateur |
| D | modules anomalib 2.5.0 de Reverse Distillation, entraînés ici | B4a Reverse Distillation |

Le pipeline C n'est pas le PatchCore publié : il omet l'agrégation locale 3×3 des caractéristiques, la réduction de la dimension des patchs à 1 024, et la repondération du score par les voisins ;
distance au plus proche voisin seul. Conformément au sujet (§8, « utiliser une implémentation de référence pour vérifier, puis réécrire le scoring »), A valide la reproduction et C est comparé à lui-même.
**Conséquence** : le paquet AD 2 (B) n'a pas été reconstruit avec le pipeline final (C) ; ses cartes et seuils ne sont pas ceux des chiffres de la grille. La matrice complète (script, implémentation, effectifs, graines,
dernier commit) est dans `docs/TRACABILITE.md`, générée par `scripts/make_traceability.py`.

## Nomenclature des briques

| nom | contenu | statut |
|---|---|---|
| B1 | banque augmentée à mémoire égale | fait (grille, une famille à la fois) |
| B2 | alignement des statistiques (a, b, instance, CORAL) | fait |
| B3 | seuil conforme | fait |
| B4a | autres modèles : PaDiM, Reverse Distillation (comparaison de nature différente) | fait (une graine, non réglé) |
| B4b | adaptateur résiduel appris du sujet (« B4 ») | fait (une graine) ; strictement optionnel dans le sujet |
| B5 | recadrage de l'objet et résolution 512 | fait : pas de gain |

## Protocole MVTec AD 2 et statut de la soumission

* Données : `can`, `vial`, `sheet_metal` (téléchargées le 2026-11-15, études locales) ; le paquet couvre 8 catégories (can, fabric, fruit_jelly, rice, sheet_metal, vial, wallplugs, walnuts) et utilise les dossiers `test_private` et `test_private_mixed`, dont les étiquettes ne sont pas publiques.
* Études locales (QR6) : photos de calibration B3 prises dans `test_public/good` du même éclairage, exclues de l'évaluation ; 20 à 60 images par condition, donc **petits effectifs** ; une graine.
* Paquet : implémentation B, 8 catégories, cartes `.tiff` flottantes (float16) et masques binaires ; seuil de masque : B3 sur les images normales de validation pour les catégories ajustées, moyenne + 3σ des scores de validation ailleurs (`thresholds_used.json`).
* Vérification : le vérificateur officiel (`check_and_prepare_data_for_upload.py`) répond « All checks successful » (8/8, rejoué le 2026-11-23). Il contrôle le format et l'exhaustivité, **pas la précision**.
* **Aucun score officiel n'est enregistré dans le dépôt** : l'envoi à benchmark.mvtec.com est une étape manuelle du propriétaire, et aucun retour du serveur n'a été consigné. Les métriques officielles (AU-PRO0.05, SegF1) ne sont donc pas connues ; les AUROC image de `receipts/` et de `results/qr6/` sont des mesures locales sur `test_public`, pas des scores du serveur.
* Quota d'envois : non consigné (voir `docs/mvtec-ad2-checklist.md`).
