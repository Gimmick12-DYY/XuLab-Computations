# Round 18: is the missing own-site signal a depth problem?

Question (user, 2026-12-08): is the raw data simply too shallow, so imputed data would be better?

1. Depth titration of CTCF, the only TF recovered.
   - Thin CTCF 5' ends (binomial, per read) to 228k, 420k and 600k reads, 3 seeds each, plus full depth.
   - Row sets: 14A distal rows (padj<0.05, R15 scoring) and R17A unique rows (pool78 scoring, ATAC control excluded).
   - The pool uses the thinned CTCF.
   - At each depth, report:
     - bootstrap own-block-first rate (500 resamples per seed) for every TF;
     - median 6-TF diagonal p;
     - CTCF track at the CTCF block, log2 centre/flank, raw and minus pool.
2. Per-TF table:
   - total 5' reads and cells;
   - FRiP in own MACS2 peaks outside the ChIP union (r14C), and FRiP in the HEK293T ATAC union;
   - n sites in 14A and R17A;
   - own-first rate in R15 (existing) and R17A (new bootstrap, full depth);
   - Spearman of own-first rate vs reads, n = 6.

Reading: if CTCF stays own-first down to 228k, depth alone does not explain why the other TFs fail.
Script: downstream/fig2_qc/r18_depth.py. Outputs go to round13/r18_*.
