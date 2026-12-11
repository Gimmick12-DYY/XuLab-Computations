# Round 20: three more angles on TF-specific signal (add-on; existing outputs unchanged)

User, 2026-12-11: "keep working on to retrieve the specific signals".

## A. Per-cell classifier: can our 6 TFs be told apart cell by cell?
- Features per cell:
  - Reads (5' ends, deduplicated) within +-250 bp of each ChIP site set: R17A unique sites and 14A distal sites, 6 + 6 sets.
  - Each count is divided by the cell's total reads (x 1e3).
  - log10 depth is included as a covariate.
- Model:
  - Multinomial logistic regression, standardised.
  - Classes balanced by downsampling each TF to the smallest TF's cell count.
  - 5-fold stratified CV.
- Outputs: 6x6 confusion matrix, per-TF recall vs chance (1/6), balanced accuracy, and a 200x label-permutation null.
- Controls with no TF information:
  - control_sets: 6 random HEK293T ATAC union sets of 1,500 peaks each (away from all row sites), plus the R17A ATAC control block;
  - depth_only.
- Matching-feature rule: predict the TF whose R17A set has the highest depth-normalised count relative to the mean over all cells. The same rule is applied when pooling k = 1, 10, 50 and 200 random cells.

## B. Genome-wide motif-instance deviation (chromVAR-style, matched background)
- Annotation:
  - HEK293T ATAC union peaks (+-250 bp around centre) with a HOCOMOCO v11 hit (FIMO p<1e-5) for CTCF, MAZ, ZBTB7A, ZIC2 or ZNF282.
  - ZNF777 has no model.
- Expectation: each peak's share of the 79-TF pooled reads.
- Deviation: (observed - expected) / expected, summed over the motif peaks.
- Background: 100 sets of HEK293T ATAC union peaks matched on GC x ATAC deciles. z = (dev - mean bg) / sd bg.
- Pseudobulk z for all 79 TFs x 5 motifs. Reported:
  - rank of the own TF among the 79 for its motif;
  - own-motif rank within each of our TFs;
  - 5x5 diagonal permutation p.
- Per cell (cells with >= 10 reads in peaks): z per cell, then mean and 95% CI per TF x motif.

## C. Duplicate removal
- Deduplicate per cell (same chr, 5' position and strand within a cell) for all 79 TFs; report the duplicate rate.
- Rerun own-block bootstrap (1,000 resamples) and diagonal p, raw vs deduplicated:
  - R17A rows with R17 pool78 scoring;
  - 14A rows with R15 scoring.

Wording: "matched background"; no bias wording in labels.
Outputs: tables `round13/r20_*`; renders `fig2_r20_{classifier,motifdev,motifdev_percell,dedup}`.
Script: `downstream/fig2_qc/r20_angles.py`.

## C2 addendum (2026-12-11, user asked for duplicate removal first)
Part C removes duplicates within a cell only. C2 measures how many additional reads share chr, 5' position and strand with a read from another cell of the same TF.
It then reruns the C scoring with one read per position across cells, for all 79 TFs, reported separately.
Same-position reads in different cells can be genuine, especially at strong sites. So this variant is a conservative upper bound on duplicate removal, not a replacement for C.
Script: `downstream/fig2_qc/r20c_crosscell.py`.
