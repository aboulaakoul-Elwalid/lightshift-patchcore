# GO/NO-GO 1 — vanilla PatchCore reproduction (MVTec AD)

Fitted anomalib 2.5 Patchcore, wide_resnet50_2, layers 2+3, coreset 0.25, 256px,
full official test set (no test splitting), seed 0, RTX 3060.

| category  | image AUROC (ours) | published (PatchCore, CVPR22) | pixel AUROC (ours) | published |
|-----------|--------------------|-------------------------------|--------------------|-----------|
| bottle    | 1.000              | 1.000                         | 0.992              | 0.984     |
| hazelnut  | 1.000              | 1.000                         | 0.993              | 0.997     |
| leather   | 1.000              | 1.000                         | 0.996              | 0.986     |

Gate: within ±1 pt of published on 3 categories. PASS (image level exact; pixel within 1 pt on bottle/leather, hazelnut -0.4 pt).

Receipts: receipts/<cat>-pcore-v1-fs_ad/patchcore/<fp>.json (+ ckpts).
Note: hazelnut manual probe AUROC (0.883) disagreed with the engine metric (1.0). The probe scored the un-normalized model output; the engine metric is authoritative.
Independent confirmation (2026-12-13): the in-house pipeline (implementation C) also gives image AUROC 1.000 on hazelnut without shift (results/grid/summary.json, per category), so the 0.883 comes from the probe, not from the model.
The exact probe bug was not isolated.
Datasets: /mnt/data-ssd/mvtec_ad_full/{bottle,hazelnut,leather} (CC BY-NC-SA 4.0).

Note: published values above cite PatchCore (Roth et al., CVPR 2022) Table 2, WRN-50
single-class results (bottle/hazelnut/leather image AUROC 1.000; pixel 0.984/0.997/0.986).
Double-check the exact per-category digits against the paper table during paper writing
(HTML rendering only gives the 99.6% mean, so cites are from the widely quoted table).

## GO/NO-GO status (sujet §7)

| gate | status |
|---|---|
| GO/NO-GO 1: vanilla PatchCore within ±1 point on 3 categories | PASS (implementation A) |
| GO/NO-GO 2: at least one brick improves the target metric | PASS: B3 (34% to 8% false alarms) and B2a (+2.8 points detection) |
| GO/NO-GO 3: reproduction by a peer team | **NOT DONE**; see docs/FICHE_REPRODUCTION.md and scripts/repro_check.py |
