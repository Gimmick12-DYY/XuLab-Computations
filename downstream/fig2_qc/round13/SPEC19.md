# Round 19: three more routes to a TF-specific tornado (add-on; Fig 2 outputs unchanged)

User, 2026-12-09: "Try more on getting the tornado TF-specific result".

Row sets:
- Main: R17A unique-peak rows, plus the random ATAC control block for display.
- Second: 14A distal rows (padj<0.05, top 1000 per TF).

Readouts for every variant and row set:
- bootstrap own-block-first rate per TF (1,000 resamples within blocks);
- point diagonal-minus-off-diagonal permutation p, for 6 TFs and without CTCF;
- own rank.

Arms 1 and 3 use held-out chromosomes, so they are compared with the R17 pool78 score on the same held-out rows.

## 1. Per-TF PATTY-style model (`model`)
- Training layout:
  - 200 bp bins.
  - Features: our TF 5'-end CPM and HEK293T OmniATAC fold-change (our caper run, `fig2_common.ATAC_BW`) in 20 x 100 bp tiles over +-1 kb, log1p.
  - Model: standardised logistic regression with balanced classes.
- Labels and split:
  - Labels: positives are that TF's ChIP summits.
  - Negatives are random genome bins (3x), the other 5 ChIP summits, OmniATAC IDR summits and our 79-TF union-peak summits, none within 500 bp of the TF's peaks.
  - Train on chr1-11; evaluate on chr12-22 and chrX only.
- AUROC on held-out chromosomes:
  - all negatives;
  - specificity AUROC: own summits vs the other-5 summits only.
- Models:
  - `full`: TF + ATAC;
  - `atac_only`: ATAC only, a labels-only control that shows how much diagonal the training labels alone produce;
  - `tf_only`.
- Tornado scoring:
  - Score each held-out row at 21 offsets (+-2 kb, 200 bp steps).
  - Block score = mean P(centre) - mean P(|offset| >= 1.2 kb).
- Caveat: the model is trained toward the ChIP, so it favours the test partly by design. The `atac_only` control quantifies that.

## 2. Matched background (`matchedbg`)
- Background candidates:
  - summits of our 79-TF union MACS2 peaks (q<0.05);
  - excluding sites within 250 bp of any of the 6 ChIP peak sets and within 2 kb of a TSS;
  - 100k random.
- Matching: for each row, the 50 nearest candidates on standardised GC (+-250 bp) and OmniATAC signal (+-250 bp).
- Scores:
  - Block score = log2((sum TF centre reads at rows + 1) / (sum mean TF centre reads at matched background + 1)), centre = +-100 bp.
  - Also a z-score: (sum x - sum mu) / sqrt(sum var_bg + sum mu), reported but not ranked.
- Tornado: log2 (row profile + 1) / (matched-background mean profile + 1).
- All rows are used, since nothing is trained.

## 3. Cell selection (`cellsel`)
- Per TF, keep cells with >= 2 reads (5' end) within +-250 bp of that TF's own-block rows on chr1-11.
- Pseudobulk those cells and evaluate the R17 pool78 score on chr12-X rows only. Selecting and testing on the same rows would be circular.
- Controls:
  - all cells from the same fragment files;
  - the same number of random cells.
- Report cells kept.

## Outputs
- Tables: `round13/r19_*`.
- Renders (R17A main set): `fig2_tornado_r19_{model,matchedbg,cellsel}{,_agg}`. Each shows ChIP/input next to our variant track.
- Wording: "matched background"; no bias wording in labels.

Script: `downstream/fig2_qc/r19_variants.py`.
