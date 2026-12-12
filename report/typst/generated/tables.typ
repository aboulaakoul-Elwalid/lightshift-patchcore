#import "../ensa_style.typ": *
#let t-main = styled-table((3.9cm, 3.2cm, 1.1cm, 1.5cm, 1.5cm, 1.1cm, 1.6cm), ("Méthode", "AUROC [IC 95 %]", "AP", "FPR", "TPR", "F1", "σ graines (FPR)",), (
("vanilla, seuil source", "0,992 [0,991 ; 0,993]", "0,997", "34,5 %", "100,0 %", "0,941", "5,0 %",),
("B1 (banque augmentée), seuil source", "1,000 [1,000 ; 1,000]", "1,000", "14,6 %", "100,0 %", "0,975", "4,7 %",),
("B2-instance (sans photo cible), seuil source", "0,996 [0,995 ; 0,997]", "0,999", "25,7 %", "99,9 %", "0,954", "4,7 %",),
("B3 seul", "0,992 [0,991 ; 0,993]", "0,997", "7,9 %", "96,1 %", "0,963", "1,9 %",),
("B1 + B3", "1,000 [1,000 ; 1,000]", "1,000", "9,4 %", "99,8 %", "0,983", "0,5 %",),
("B2a (moyenne) + B3", "0,997 [0,995 ; 0,998]", "0,999", "8,5 %", "98,9 %", "0,980", "2,5 %",),
("B2b (moyenne + écart-type) + B3", "0,997 [0,996 ; 0,998]", "0,999", "16,9 %", "99,6 %", "0,970", "1,8 %",),
("B2-instance + B3", "0,996 [0,995 ; 0,997]", "0,999", "7,6 %", "98,3 %", "0,978", "2,7 %",),
("B2-CORAL (covariance) + B3", "0,993 [0,992 ; 0,995]", "0,994", "77,5 %", "100,0 %", "0,863", "0,8 %",),
("B1 + B2a + B3", "1,000 [1,000 ; 1,000]", "1,000", "9,2 %", "99,8 %", "0,983", "0,3 %",),
))

#let t-pair = styled-table((5.2cm, 3.6cm, 3.6cm, 3.6cm), ("Méthode contre « B3 seul » (points)", "Δ AUROC", "Δ TPR", "Δ FPR",), (
("vanilla, seuil source", "+0,0 [+0,0 ; +0,0]", "+3,9 [+3,5 ; +4,2]", "+26,6 [+25,8 ; +27,3]",),
("B1 (banque augmentée), seuil source", "+0,8 [+0,6 ; +0,9]", "+3,8 [+3,5 ; +4,2]", "+6,7 [+5,7 ; +7,6]",),
("B2-instance (sans photo cible), seuil source", "+0,4 [+0,2 ; +0,5]", "+3,7 [+3,4 ; +4,1]", "+17,8 [+17,1 ; +18,5]",),
("B1 + B3", "+0,8 [+0,6 ; +0,9]", "+3,6 [+3,3 ; +3,9]", "+1,5 [+0,9 ; +2,1]",),
("B2a (moyenne) + B3", "+0,5 [+0,3 ; +0,6]", "+2,8 [+2,5 ; +3,0]", "+0,6 [+0,4 ; +0,9]",),
("B2b (moyenne + écart-type) + B3", "+0,5 [+0,4 ; +0,6]", "+3,5 [+3,2 ; +3,8]", "+9,0 [+8,4 ; +9,6]",),
("B2-instance + B3", "+0,4 [+0,2 ; +0,5]", "+2,2 [+1,9 ; +2,4]", "-0,3 [-0,8 ; +0,1]",),
("B2-CORAL (covariance) + B3", "+0,1 [-0,0 ; +0,4]", "+3,8 [+3,5 ; +4,2]", "+69,6 [+68,8 ; +70,4]",),
("B1 + B2a + B3", "+0,8 [+0,6 ; +0,9]", "+3,6 [+3,3 ; +3,9]", "+1,3 [+0,6 ; +1,8]",),
))

#let t-cat = styled-table((2.1cm, 2.6cm, 2.6cm, 2.6cm, 2.6cm, 2.6cm, 2.6cm), ("Catégorie", "B3 seul", "B2a+B3", "B2b+B3", "instance+B3", "CORAL+B3", "B1+B3",), (
("bottle", "0,989 / 13 % / 98 %", "0,991 / 13 % / 98 %", "0,996 / 15 % / 99 %", "0,993 / 9 % / 98 %", "1,000 / 52 % / 100 %", "1,000 / 14 % / 100 %",),
("hazelnut", "0,988 / 2 % / 91 %", "0,999 / 2 % / 99 %", "1,000 / 4 % / 100 %", "0,995 / 3 % / 97 %", "0,982 / 83 % / 100 %", "1,000 / 3 % / 100 %",),
("leather", "0,999 / 9 % / 100 %", "0,999 / 11 % / 100 %", "0,995 / 32 % / 100 %", "0,999 / 11 % / 99 %", "0,999 / 97 % / 100 %", "0,999 / 11 % / 100 %",),
))

#let t-layers = styled-table((3.5cm, 2cm, 2cm, 2cm, 2cm, 2cm, 2cm), ("Configuration", "AUROC", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3",), (
("couche 2 seule", "0,980", "26 %", "11 %", "94 %", "0,998", "98 %",),
("couche 3 seule", "0,989", "29 %", "7 %", "96 %", "0,997", "98 %",),
("couches 2 + 3", "0,994", "27 %", "8 %", "97 %", "0,998", "99 %",),
))

#let t-coreset = styled-table((3.5cm, 2cm, 2cm, 2cm, 2cm, 2cm, 2cm), ("Configuration", "AUROC", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3",), (
("coreset 1 %", "0,979", "40 %", "10 %", "94 %", "0,994", "98 %",),
("coreset 10 %", "0,990", "29 %", "10 %", "96 %", "0,997", "99 %",),
("coreset 25 %", "0,994", "27 %", "8 %", "97 %", "0,998", "99 %",),
("coreset 1 % + B1", "1,000", "16 %", "12 %", "99 %", "1,000", "99 %",),
("coreset 10 % + B1", "1,000", "16 %", "12 %", "100 %", "1,000", "100 %",),
("coreset 25 % + B1", "1,000", "13 %", "10 %", "100 %", "1,000", "100 %",),
))

#let t-q6 = styled-table((2cm, 0.8cm, 1.9cm, 1.9cm, 1.9cm, 1.9cm, 1.9cm, 1.9cm, 1.9cm), ("Catégorie AD 2", "k", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "FPR B2a+B3", "TPR B2a+B3",), (
("can", "11", "0,44", "60 %", "8 %", "4 %", "0,43", "8 %", "4 %",),
("sheet_metal", "3", "0,81", "20 %", "25 %", "56 %", "0,83", "25 %", "62 %",),
("vial", "4", "0,88", "30 %", "20 %", "69 %", "0,87", "20 %", "68 %",),
))

#let t-lim = styled-table((2.4cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm), ("Perturbation", "AUROC vanilla", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3", "AUROC CORAL", "FPR CORAL+B3",), (
("aucune", "1,000", "12 %", "12 %", "100 %", "1,000", "100 %", "1,000", "74 %",),
("flou gaussien", "1,000", "51 %", "13 %", "99 %", "1,000", "99 %", "0,999", "88 %",),
("perspective", "0,937", "76 %", "2 %", "84 %", "0,945", "86 %", "1,000", "54 %",),
("rotation", "0,817", "98 %", "7 %", "55 %", "0,845", "64 %", "1,000", "66 %",),
))

#let t-pix = styled-table((2.6cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm), ("Condition", "AUROC pixel vanilla", "AU-PRO vanilla", "AUROC pixel B2a", "AU-PRO B2a", "AUROC pixel instance", "AU-PRO instance",), (
("clean", "0,989", "0,923", "0,989", "0,923", "0,988", "0,922",),
("brightness-s3", "0,989", "0,919", "0,989", "0,921", "0,988", "0,925",),
("color_temp-s3", "0,988", "0,918", "0,988", "0,920", "0,988", "0,918",),
("contrast-s3", "0,988", "0,922", "0,988", "0,922", "0,988", "0,921",),
("gamma-s3", "0,988", "0,924", "0,988", "0,923", "0,988", "0,922",),
("shading-s3", "0,949", "0,768", "0,976", "0,849", "0,974", "0,856",),
))

#let t-models = styled-table((7.2cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm), ("Modèle / méthode", "AUROC", "FPR seuil source", "FPR B3", "TPR B3",), (
("PaDiM (gaussienne par position), B3 seul", "0,926", "29 %", "9 %", "80 %",),
("PaDiM + B2a + B3", "0,936", "26 %", "9 %", "81 %",),
("Reverse Distillation (appris), B3 seul", "0,994", "26 %", "15 %", "97 %",),
("PatchCore, B3 seul (mêmes conditions)", "0,998", "36 %", "12 %", "98 %",),
("PatchCore + B2a + B3 (mêmes conditions)", "1,000", "32 %", "14 %", "99 %",),
("adaptation affine au test, inspirée de RoDA (simplifiée) + B3", "1,000", "12 %", "13 %", "100 %",),
))

#let t-ins = styled-table((3cm, 3.2cm, 3.2cm, 3.2cm, 3.2cm), ("Alignement", "FPR, seuil sur les 10 photos d'ajustement", "FPR, seuil sur 10 autres photos", "Score moyen, photos d'ajustement", "Score moyen, photos non vues",), (
("B2a", "12 %", "6 %", "0,342", "0,346",),
("B2b", "19 %", "8 %", "0,326", "0,348",),
("CORAL", "76 %", "7 %", "0,293", "0,383",),
("aucun alignement", "11 %", "5 %", "0,374", "0,379",),
))

#let t-con10 = styled-table((4.4cm, 3cm, 3cm, 3cm), ("Photos défectueuses parmi la calibration", "Seuil B3", "FPR", "TPR (défauts détectés)",), (
("0 sur 10", "0,48", "7,0 %", "91 %",),
("1 sur 10", "0,76", "0,1 %", "52 %",),
("2 sur 10", "0,81", "0,0 %", "44 %",),
("3 sur 10", "0,86", "0,0 %", "29 %",),
))

#let t-con50 = styled-table((4.4cm, 3cm, 3cm, 3cm), ("Photos défectueuses parmi la calibration", "Seuil B3", "FPR", "TPR (défauts détectés)",), (
("0 sur 50", "0,47", "8,0 %", "91 %",),
("2 sur 50", "0,48", "4,3 %", "91 %",),
("4 sur 50", "0,50", "1,7 %", "91 %",),
("5 sur 50", "0,66", "0,1 %", "79 %",),
("8 sur 50", "0,77", "0,0 %", "57 %",),
))

#let t-neg = styled-table((3.6cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm), ("Catégorie / type de défaut", "AUROC vanilla", "AUROC B2a", "AUROC B2b", "pire écart B2a (pts)", "pire écart B2b (pts)", "TPR vanilla+B3", "TPR B2a+B3",), (
("bottle / broken_large", "1,000", "1,000", "1,000", "+0,0", "-0,1", "100 %", "100 %",),
("bottle / broken_small", "1,000", "1,000", "1,000", "+0,0", "-0,2", "100 %", "100 %",),
("bottle / contamination", "0,986", "0,997", "0,999", "+0,0", "-0,2", "98 %", "99 %",),
("hazelnut / crack", "0,992", "1,000", "1,000", "+0,0", "-0,1", "87 %", "98 %",),
("hazelnut / cut", "0,995", "0,997", "0,999", "+0,0", "-0,2", "94 %", "98 %",),
("hazelnut / hole", "0,998", "1,000", "1,000", "+0,0", "-0,1", "96 %", "100 %",),
("hazelnut / print", "0,999", "1,000", "0,999", "+0,0", "-0,2", "88 %", "96 %",),
("leather / color", "1,000", "1,000", "0,978", "+0,0", "-4,8", "99 %", "100 %",),
("leather / cut", "1,000", "1,000", "0,993", "+0,0", "-1,0", "100 %", "100 %",),
("leather / fold", "1,000", "1,000", "0,990", "+0,0", "-1,5", "100 %", "100 %",),
("leather / glue", "1,000", "1,000", "0,996", "+0,0", "-0,9", "100 %", "100 %",),
("leather / poke", "1,000", "1,000", "0,994", "+0,0", "-1,4", "100 %", "100 %",),
))

#let t-b5 = styled-table((2.5cm, 2.3cm, 3.5cm, 3.5cm, 2.5cm), ("Catégorie", "Taille", "Prétraitement", "Surface conservée", "AUROC",), (
("can", "256", "image entière", "100 %", "0,477",),
("can", "256", "recadrage objet", "83 %", "0,470",),
("can", "512", "image entière", "100 %", "0,489",),
("can", "512", "recadrage objet", "83 %", "0,472",),
("vial", "256", "image entière", "100 %", "0,850",),
("vial", "256", "recadrage objet", "96 %", "0,830",),
("vial", "512", "image entière", "100 %", "0,794",),
("vial", "512", "recadrage objet", "96 %", "0,819",),
))

#let t-alarm = styled-table((2cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm), ("Catégorie", "Moyenne du bruit nul", "Conditions nocives", "Règle A : nuisance détectée", "Règle A : inoffensif épargné", "Règle B : nuisance détectée", "Règle B : inoffensif épargné", "AUROC de la dérive",), (
("bottle", "0,013", "11/25", "11/11", "3/14", "11/11", "0/14", "0,94",),
("hazelnut", "0,030", "6/25", "6/6", "12/19", "6/6", "1/19", "1,00",),
("leather", "0,029", "21/25", "17/21", "4/4", "21/21", "0/4", "0,92",),
))

#let t-b1fam = styled-table((3cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm, 2.1cm), ("Banque entraînée avec", "test : clean", "test : gamma", "test : brightness", "test : contrast", "test : color_temp", "test : shading",), (
("banque simple", "8 %", "15 %", "14 %", "12 %", "19 %", "99 %",),
("gamma", "7 %", "4 %", "12 %", "7 %", "16 %", "100 %",),
("brightness", "5 %", "10 %", "12 %", "8 %", "16 %", "98 %",),
("contrast", "9 %", "10 %", "13 %", "6 %", "20 %", "100 %",),
("color_temp", "7 %", "9 %", "12 %", "8 %", "14 %", "100 %",),
("shading", "10 %", "12 %", "14 %", "10 %", "21 %", "21 %",),
))

#let t-adapter = styled-table((3.8cm, 2.4cm, 2.4cm, 2.4cm, 2.4cm, 2.4cm), ("Adaptateur résiduel (B4)", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR B3", "TPR B3",), (
("aucun adaptateur", "1,000", "0,998", "36 %", "12 %", "98 %",),
("rang 64", "1,000", "0,996", "41 %", "13 %", "96 %",),
("rang 256", "0,999", "0,997", "22 %", "8 %", "98 %",),
("rang plein (1 536)", "0,999", "0,996", "13 %", "9 %", "94 %",),
("rang 256, 2 couches", "0,999", "0,997", "26 %", "10 %", "94 %",),
))

#let t-rdsens = styled-table((3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm), ("Reverse Distillation", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR source (ombrage)", "FPR B3", "TPR B3",), (
("30 époques", "1,000", "0,997", "27 %", "99 %", "9 %", "97 %",),
("100 époques", "1,000", "0,994", "26 %", "92 %", "15 %", "97 %",),
("200 époques", "1,000", "0,989", "26 %", "100 %", "11 %", "97 %",),
))

#let t-roda = styled-table((7.2cm, 2.3cm, 2.3cm, 2.3cm, 2.3cm), ("Méthode (mêmes conditions : 1 graine, sévérité 3, k = 10)", "AUROC", "FPR seuil source", "FPR B3", "TPR B3",), (
("PatchCore, B3 seul", "0,998", "36 %", "12 %", "98 %",),
("PatchCore + B2a + B3", "1,000", "32 %", "14 %", "99 %",),
("adaptation affine simplifiée + B3", "1,000", "12 %", "13 %", "100 %",),
("RoDA-BN : adaptation des BatchNorm + Sinkhorn + B3", "0,996", "20 %", "15 %", "99 %",),
))

#let t-gen = styled-table((3.6cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm, 1.8cm), ("Jeu / catégorie", "AUROC propre", "AUROC décalé", "FPR seuil source", "FPR B3", "TPR B3", "AUROC B2a", "TPR B2a+B3",), (
("loco / breakfast_box", "0,76", "0,76", "16 %", "11 %", "54 %", "0,76", "54 %",),
("loco / juice_bottle", "0,87", "0,74", "52 %", "12 %", "51 %", "0,79", "56 %",),
("loco / pushpins", "0,81", "0,79", "56 %", "9 %", "51 %", "0,81", "55 %",),
("visa / candle", "0,88", "0,81", "41 %", "11 %", "39 %", "0,82", "41 %",),
("visa / capsules", "0,77", "0,79", "13 %", "3 %", "40 %", "0,79", "42 %",),
("visa / macaroni1", "0,68", "0,64", "19 %", "4 %", "10 %", "0,67", "11 %",),
("visa / pcb1", "0,85", "0,82", "21 %", "8 %", "41 %", "0,83", "42 %",),
))

#let t-loco = styled-table((3cm, 2.7cm, 2.7cm, 2.7cm, 2.7cm), ("Catégorie MVTec LOCO", "AUROC logique, propre", "AUROC structurel, propre", "AUROC logique, décalé", "AUROC structurel, décalé",), (
("breakfast_box", "0,711", "0,801", "0,712", "0,800",),
("juice_bottle", "0,870", "0,875", "0,735", "0,744",),
("pushpins", "0,806", "0,808", "0,833", "0,746",),
))
