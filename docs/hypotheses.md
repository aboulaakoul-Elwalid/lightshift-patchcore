# Registered hypotheses and research questions

Registered before running any experiment. Each entry is dated and falsifiable.
Later results must reference these IDs; hedges and amendments get a new dated
section, never an in-place edit.

Registration: 2026-11-15 (week 0, before any LightShift experiment ran).
Prior in-house evidence (single category, clean + 2 shifts, raw-vs-clipped
scores) is listed at the bottom as context, not as confirmation.

## QR1 — Does per-channel feature-statistic drift predict accuracy drop?

Hypothesis: across lighting shifts (gamma, brightness, contrast, colour
temperature, directional shading; 3-5 severities) and layers (layer2, layer3),
the Cohen's-d-style shift of per-channel patch-embedding statistics
(||mu_shift - mu_ref||, mean over channels) correlates with AUROC drop with
Spearman rho >= 0.6 per category.

Falsified if median rho across categories/shift families < 0.35 or if any
modifier (B2 variant) breaks the rank ordering implied by measured drift.

## QR2 — AUROC vs F1 at fixed threshold disagree under shift

Hypothesis: at severity >= 2 shifts, measuring AUROC only overstates usable
quality: F1 (image level) at the source-lighting threshold drops by >= 15
percentage points more than AUROC, on at least one of the three categories.

Falsified if median (AUROC drop - F1@source-threshold drop) over
categories x shifts x severities < 5 points.

## QR3 — B3 conformal threshold retains coverage under shift

Hypothesis: with n >= 20 target normals and alpha = 0.1, the B3 threshold keeps
realized per-shift FPR <= alpha + one small-sample quadratic band implied by
Beta(n+1-k,k), without retraining, for every lighting shift family, in >= 2 of
3 categories. A naive source threshold does not satisfy this at severity >= 2.

Falsified if realized FPR exceeds alpha + band in >= 2 of 3 categories.

## QR4 — B2 alignment recovers accuracy with small n

Hypothesis: AdaBN-style alignment from k=10 target normals recovers >= 50% of
the AUROC drop measured between n=0 and n=50 (the "n-curve"), averaged over
categories and moderate-severity shifts; no variant erases discoloured defects
(negative control: defect visible at reference, colour-matched at target, must
stay detectable at >= 80% of reference AU-PRO).

## QR5 — Cost budget

Hypothesis: the full serving path (predict + capacitate-to-n<=50 calibration)
runs within 2x vanilla latency, p95, on the hardware used for the report, with
bank size held at the reproduction config.

## QR6 — External validity on MVTec AD 2

Hypothesis: gains transfer to the MVTec AD 2 can/vial/sheet_metal public test
splits; at least the sign of (proposed - vanilla) image-level SegF1 /
AUROC delta is preserved for moderate shifts, using calibration normals drawn
from validation split only.

## Prior in-house evidence (context only, 2026-11-12 measurements)

- Raw (unclamped) anomalies scores are required: clamped post-processed scores
  collapse the score distribution used by B2/B3. Seed the raw-score forward-hook
  pattern from `apps/vision-inspection/raw_score_sweep.py` of smartex-lab-p0.
- The sujet's B3 wording ("k-th largest") is backwards; correct reading is
  k-th smallest, else n=50, alpha=0.1 rejects ~90% of good parts. Fix
  documented, tests to be written here.
- Pilot drift-vs-AUROC table exists for one category and two shifts; did not
  yet implement the QR1 correlation proper (no severity ladder, no per-layer).

---

## Amendment 2026-11-23 — corrections and results (appended; nothing above was edited)

### Corrections to the earlier pilot (scripts/pilot_shift_eval.py)
- **B2a oracle.** The pilot estimated the mean gap as mu(shifted target photos) - mu(the same photos, clean). A deployment has no clean twins.
  The deployable estimator compares the k target photos with the memory-bank images' own moments (src/lightshift/b2.py).
- **B2b bug.** The pilot multiplied centred features by the target std instead of rescaling by sd_ref / sd_target. The corrected B2b is unit-tested.
  The pilot's "B2b fails" is withdrawn; it was an implementation error, not a finding.
- **Gamma direction.** x**g with g < 1 *brightens*; the comment in shift.py said "darkens". Comment fixed; parameters unchanged.

### QR4 (protocol: scripts/qr4_ncurve.py; data: results/qr4/; summary: results/qr4/qr4_summary.md)
Seeded split of train/good: 60% bank, 10% source calibration, 30% target pool. 5 families x severities {2,3,4} + clean control,
k in {5,10,25,50}, 10 draws per k, 3 categories (bottle, hazelnut, leather).
- Reading of the registered wording used: gain(k=10)/gain(k=50) >= 0.5 on conditions with gain(50) > 0.005.
  Result: median ratio 1.00 for B2a and B2b; >= 0.5 in 100% of conditions. B2a saturates already at k = 5; B2b needs k >= 25 for a stable false-alarm rate.
- Share of the vanilla AUROC drop recovered (7 of 45 conditions with drop >= 0.01): B2a ~ 0.48, corrected B2b ~ 0.84.
- B2a at k=10 raises TPR at the conformal threshold from 96.1% (B3 only) to 98.8%; deployable B2a matches the paired-twin oracle (AUROC 0.996 both).
- **Negative control (discolouration) was NOT run.** A related check, calibration contamination, is in results/contamination/ (see report Part D).
- Verdict: partially supported (see report D3 for the caveats).

### QR3 (same runs)
- Source threshold at severities 2/3/4: mean FPR 31% / 36% / 52% (vs ~12% clean).
- Conformal threshold from k photos: mean FPR 17.6% (k=5), 9.6% (10), 7.1% (25), 9.2% (50). Theory (n+1-k)/(n+1): 16.7%, 9.1%, 7.7%, 9.8%.
- Per category at k=25: hazelnut 2%, leather 7%, bottle 12% (k=50: 18%). Two of three categories at or below alpha: not falsified under the registered rule.
- Guarantee needs n >= (1-alpha)/alpha = 9 photos for alpha = 0.1; k=5 shows the predicted excess.

### QR2 (computed 2026-11-23 from results/qr4/qr4_rows.csv; vanilla, source threshold; 45 shifted conditions)
F1 derived from stored FPR/TPR and test-set sizes. Median (F1 drop - AUROC drop) = 1.4 points (bottle 2.3, hazelnut 0.0, leather 1.4) < 5: **falsified by the registered rule.**
The >= 15-point effect occurs in 4 of 45 conditions, all hazelnut (max 20.6). Cause: defect-heavy test sets (63/83, 70/110, 92/124 defective): flagging everything still gives
F1 = 2*prevalence/(1+prevalence) ~ 0.78-0.86. FPR is prevalence-independent and is the metric used from here on.

### QR1 (scripts/qr1_drift.py; results/qr1/)
Spearman rho(drift_all, AUROC drop) = 0.52 bottle, 0.77 hazelnut, 0.57 leather (median 0.57): above the falsification line (0.35), below the 0.6 target in two of three categories: **partially supported.**
rho(drift_all, FPR at source threshold) = 0.76-0.89; rho(drift_all, mean good score) = 0.87-0.95.

### QR5 (scripts/qr5_latency.py; results/qr5/)
Serving path (B2a + B3) p95 / vanilla p95 = 0.92 (CPU), 1.00 (GPU); one-off calibration with k=10 photos 0.6 s (GPU). **Supported.** CPU absolute numbers were measured under heavy machine load; only the ratio is reliable.

### QR6 (scripts/qr6_natural.py; results/qr6/): REAL lighting in AD 2 test_public
AD 2 test_public contains each scene under regular / overexposed / underexposed / shift_1..4, which gives a natural lighting-shift test (train and validation are all regular).
Vanilla source-threshold FPR: vial overexposed 80%, underexposed 100%; sheet_metal shift_2 50%; AUROC vial 0.95 (regular) -> 0.72 (overexposed).
B3 (k photos): FPR = 33/25/20% for k=2/3/4 on vial and 8.9/8.3% for k=8/11 on can, matching 1/(k+1). B2a neutral-to-slightly-negative on vial, +0.01..0.02 on sheet_metal; B2b collapses on sheet_metal at k=2-3. Can baseline at chance.
**Verdict: B3 transfers; B2 not demonstrated** (k <= 4, tiny samples). The earlier synthetic-shift-on-AD2 plan was dropped in favour of this.

### B1 (scripts/run_extra.py b1; results/b1/): augmented bank at equal memory
Source-threshold FPR 39.7% (vanilla) -> 19.7% (all families augmented), but unseen families do not improve (shading 90%, colour_temp 28%). AUROC under shading 0.973 -> 0.998 (seen) vs B2a 0.981.
B1 gives no coverage guarantee; B3 on top gives 9.6%. The "seen" arm uses the same generator/seeds as the test shifts (near-oracle).

### QR5 re-measurement and calibration contamination (2026-11-23)
- QR5 repeated (results/qr5/qr5.json; first run kept as qr5_loaded_run1.json): p95 ratio serving/vanilla 0.97 (CPU), 0.95 (GPU). CPU p50 ~ 307-327 ms under load average 4-8 on 6 cores (threads 10): absolute CPU numbers are not benchmark quality; the earlier informal 84 ms figure was on a quieter machine.
- Contamination (scripts/contamination.py; results/contamination/): m defective photos among the k calibration photos. k=10 (threshold = max): m=1 drops TPR 91% -> 52%, m=3 -> 29%; B2a gives no protection.
  k=50 (k_rank=46): TPR flat at 91% for m = 0, 2, 4, then 79% at m=5 and 57% at m=8: cliff at m > n-k, as the rank argument predicts. Discolouration negative control still NOT run.

### External issues triaged 2026-11-25
- #3 (pilot B2b multiplied by std): already fixed in src/lightshift/b2.py (unit-tested); the pilot script is now fixed too and marked superseded. The pilot's "B2b breaks" claim is void.
- #4: fixed gamma comment (earlier), vial pixel AUROC 0.924, 16x16 grid, coreset wording, native-resolution claim, QR1/QR2 ledger wording in the old make_report.py; B3 clamp is not conservative when alpha < 1/(n+1) (docstring corrected); misnamed test renamed. Not done: committing raw pilot results (results/pilot is now tracked).
- #1 (B3 alone costs recall under directional shading): consistent with our QR4/contamination findings (B3 fixes FPR, not detection). The suggested next test, B2 before B3 on the same case, is what results/qr4 contains (B2a raises TPR at the same FPR under shading). The mlops branch it cites is not in this repository.
- #2 (QR1 drift statistic noisy on leather, clean baseline 0.213): plausible, texture images vary more per image; our QR1 run also had its weakest correlation on bottle/leather. A bootstrapped-null z-score is a reasonable follow-up; not implemented.

### Follow-up runs (2026-12-09)
- **Negative control (scripts/negctl.py; results/negctl/)**: per real defect type, k=10, 10 draws, shifts none/colour_temp-3/brightness-3/shading-3. B2a never lowers AUROC (worst change 0.0); B2b loses up to 4.8 points on leather/color (shading-3), mean -0.2 points over all types; at k=25 worst -0.7. Not falsified (threshold 5 points). Low power (many cells at AUROC 1.0); the registered colour-matched construction was NOT built.
- **Drift alarm (scripts/drift_alarm.py; results/drift_alarm/)** for issue #2: leather null mean 0.029 (same as hazelnut 0.030): the reviewer's 0.213 is not reproduced here. Drift ranks harm well (AUROC 0.94 / 1.00 / 0.92) but both a 3x-null-mean rule and a 95th-percentile rule flag most harmless shifts too. Partial; a harm-tied limit needs labelled shifts.
- **B4a, other models (scripts/b4_padim.py; src/lightshift/padim.py; results/b4/)**: PaDiM-style scorer on the same backbone. Source-threshold FPR 29% under shift (PatchCore ~40%), B3 gives 9.2%, B2a +1 point AUROC and +1.5 points TPR. Same backbone, so only the decision model varies. Trained second model NOT run.
- **B5 (scripts/b5_crop.py; results/b5/)**: object crop and 512 px on AD 2 can and vial: no gain (can 0.47-0.49 everywhere; vial best at plain 256 px, 0.850). Object fills 83% (can) and 96% (vial) of the frame. Native-resolution tiling NOT tried.

### Full grid and sujet completion (2026-12-10)
- **Grid (scripts/full_grid.py, grid_analyze.py; results/grid/):** 3 categories x 3 seeds x 15 shifted conditions, k=10, 5 draws; bootstrap CIs over test images only. Vanilla source threshold: AUROC 0.992, FPR 34.4%. B3 only: FPR 7.9%, TPR 96.2%. B2a+B3: FPR 8.5%, TPR 98.9%, AUROC +0.4 points [+0.3; +0.6]. B2-instance (no target data): source-threshold FPR 25.7%. B2b+B3 FPR 16.9%, CORAL+B3 FPR 77.5%. B1 AUROC 1.000 (seen families, near-oracle).
- **In-sample bias (scripts/insample_check.py; results/insample/), NOT registered:** fitting the alignment and setting the B3 threshold on the same photos inflates false alarms: CORAL 76% -> 7%, B2b 19% -> 8% with a threshold set on 10 other photos. B3's exchangeability assumption fails when the scores depend on the same photos.
- **Limits (scripts/qr6_limits.py; results/limits/), sujet QR6:** blur harmless for ranking (AUROC 1.000, source-threshold FPR 51%, B3 fixes); perspective AUROC 0.94, rotation 0.82 (leather 0.73): B2a/B3 do not repair ranking; prediction of the sujet confirmed. Logical anomalies not tested.
- **Pixel (scripts/pixel_shift.py; results/pixel/):** shading-3: AU-PRO 0.923 -> 0.768, pixel AUROC 0.989 -> 0.949; B2a recovers 0.849 / 0.976; other families ~ no effect.
- **Literature comparison (scripts/baseline_tta.py; results/tta/):** a simplified, RoDA-inspired affine test-time adaptation (NOT a reproduction of arXiv 2503.14910): source-threshold FPR 12% vs 32% (B2a) vs 36% (none), TPR ~100%; one seed, severity 3.
- **Different model (scripts/b4_rd.py; results/rd/):** Reverse Distillation trained per category (100 epochs); see results/rd/rows.csv and the report.
- **Not done:** B1 one family at a time, the sujet's learned adapter B4b (1x1 residual conv with contrastive loss; done 2026-12-12), VisA, MVTec LOCO logical anomalies, bootstrap over seeds, a fair RoDA reproduction, a second AD 2 category set beyond can/vial/sheet_metal.

### Compléments (2026-12-12)
- **B1 une famille à la fois (results/b1family/):** chaque banque n'aide que sur sa propre famille de décalage (ombrage : 99 % → 21 % de fausses alarmes seulement avec la banque « shading »). Pas de généralisation hors famille.
- **Adaptateur appris B4b du sujet (results/b4adapter/), 1 graine:** rang plein 36 % → 13 % de fausses alarmes au seuil source, mais AUROC non amélioré (0,996 contre 0,998) et détection B3 plus faible (94 %).
- **Variance entre graines:** écart-type du FPR au seuil source de 5 points (3 graines) ; non inclus dans les IC bootstrap.

### Compléments (2026-12-13)
- **Docker:** image construite avec Podman (stockage sur disque secondaire), 2,4 Go, `/health` OK. Non publiée sur un registre.
- **VisA / MVTec LOCO (scripts/generality.py ; results/generality/), 2 graines, ≤ 300 images normales :** B3 réduit les fausses alarmes de 13–56 % à 3–12 % ; l'AUROC propre de notre PatchCore y est de 0,68–0,88 donc la détection après B3 est faible (10–56 %). Anomalies logiques : AUROC non systématiquement inférieur aux structurelles (breakfast_box 0,71 contre 0,80). B2a : gain visible seulement sur juice_bottle et candle.
- **Reverse Distillation, sensibilité aux époques (30/100/200):** l'effondrement sous ombrage (92–100 %) persiste ; FPR après B3 9–15 %.
- **RoDA-BN (scripts/roda_bn.py ; results/roda/), 1 graine :** adaptation des BatchNorm + Sinkhorn : FPR au seuil source 36 % → 20 %, mais 84 % sous ombrage. Non vérifié contre les chiffres du papier.
- **Non fait :** reproduction par une équipe tierce (GO/NO-GO 3), test à défauts de couleur appariée, bénéfice de B2 sur éclairage réel AD 2.

### Clarification des protocoles (2026-12-13, après retour de l'encadrant)
- Nomenclature fixée : B4a = autres modèles (PaDiM, Reverse Distillation), B4b = adaptateur appris du sujet, B5 = recadrage.
- Trois implémentations distinguées (A anomalib, B pilote, C maison) ; chaque résultat est rattaché à son script, son implémentation, ses effectifs et son commit dans `docs/TRACABILITE.md`.
- Le paquet AD 2 a été construit avec l'implémentation B ; aucun score officiel n'existe ; la conformité du paquet n'est pas un score.
- GO/NO-GO 3 non réalisé ; fiche et script de reproduction fournis (`docs/FICHE_REPRODUCTION.md`, `scripts/repro_check.py`).
- Aucune nouvelle variante n'est ajoutée avant ces clôtures.
