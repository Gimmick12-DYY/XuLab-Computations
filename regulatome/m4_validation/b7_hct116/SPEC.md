# Independent confirmation on X-Atlas/Orion HCT116 (B7)
Status: DECLARED 2026-11-09 20:15 before any HCT116 read; Yuyang go 20:19 ("Yes let's go"), covering the one FigShare download (10.25452/figshare.plus.29190726, HCT116 h5ad). HCT116 data never read in this project.

Purpose: decide between two frozen TF-to-gene scores on an unused dataset:
- (a) core = raw binding x ABC (r5_core manifest v7)
- (e) binding-only = raw binding summed over the same ABC-linked elements (B6 list e, b6_lists.py)

Both lists come from HEK293T binding. HCT116 is a different line, so a positive result is a conservative confirmation and a null result is not a refutation.

Processing (mirrors B1/B2, no new choices):
- Cells with two matching sgRNAs for a panel TF, and NTC matched by GEM group.
- Universe = genes detected in >= 10% of NTC cells in HCT116.
- Response = cp10k log1p difference vs matched NTC, double-centred within the universe.
- Arm 1: per-GEM NTC Q3 UMI cut, >= 50 cells. Arm 2: all cells, >= 50 cells.
- A TF enters if >= 50 list genes fall in the universe.
- Lists are the frozen HEK293T lists (a), (e), (d) accessibility-only, (b) promoter-only and (c) distal-only. Nothing is rebuilt.

Statistics (identical to B6, Addenda 1 and 2):
- Effect = mean |R| over list genes, minus the mean over 1,000 expression-matched random sets, divided by their SD (b3b4.py score(), seed 20261109+2).
- PRIMARY: pooled (e) minus (a), with a bootstrap over TFs (10,000 draws) and a two-sided sign test; also (a) minus (d) and (e) minus (d).
- Decision rule: adopt (e) as the core if (e)-(a) is positive with a 95% CI excluding 0 in Arm 2 (Arm 1 if Arm 2 has < 30 TFs). Keep (a) if the CI includes 0 or favours (a). Report both either way.
- CO-PRIMARY: Fisher OR among top-5% responders for (a), (e) and (d); pooled median OR and log-OR differences as in B6.
- SECONDARY: (b), (c), ceiling-weighted versions, and leave-NRF1-out for every pooled statistic. No diagonal test.
- Outputs go to m4_validation/b7_hct116/. The README must state "first HCT116 read, fourth Perturb-seq read overall". Write manifest_b7 last, and commit scripts by name.
- Resources: stream the HCT116 h5ad in batches as for HEK293T (B1 took 12 tasks); scoring takes < 15 min.
