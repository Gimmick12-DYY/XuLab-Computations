# Round 15: robustness and figure for the distal result (declared 2026-12-07, before any result)
Round 14A (distal ChIP-differential peaks, pool-subtracted block score) gave own block first for 4/6 TFs, diag-off
p = 0.011 (no CTCF 0.067); summit-group p = 0.0056 (no CTCF 0.033). Round 15 tests how stable that is.
- Rows: 14A recipe (round 11 DESeq2, LFC > 1, summit > 1 kb from TSS, not CpG-island-like, top 1,000 by LFC) at two
  cutoffs: padj < 0.05 (= 14A) and padj < 1e-5.
- Score: 14A pool score (log2 centre/flank of our TF minus the same for the 78-TF pool; centre +-100 bp, flank 1-2 kb).
- Bootstrap: 1,000 resamples of rows with replacement within each block (seed 15). Report per TF the fraction of
  resamples where its own block ranks first; diag-off statistic and its 720-permutation p per resample (median, 95%
  interval, fraction p < 0.05); same without CTCF (120 permutations). Summit-group 6x6 at both cutoffs (point value).
- Figure: 6x6 grid, rows = our TF, columns = ChIP block; block-mean (our CPM - pool CPM) profile, +-2 kb, Gaussian
  sigma 100 bp, 95% bootstrap band; own block framed. Outputs fig2_profiles_r15_distal, fig2_profiles_r15_distal_q1e5.
Script downstream/fig2_qc/r15_distal_boot.py; panel paper_figures/fig2/panels/n_profiles15.py.
