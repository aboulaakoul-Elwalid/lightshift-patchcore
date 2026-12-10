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
