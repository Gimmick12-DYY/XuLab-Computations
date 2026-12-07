# Round 14: remove the shared layer, four variants (declared 2026-12-07, before any result)
Supersedes the first draft of this file (commit 1315a0e; never run). User (03:44Z): "Continue working on how to retrieve
the robustness... This is not what we expected". Goal: a setting where our TF shows own-TF signal at ChIP-specific
sites. In every tornado so far our raw CPM peaks highest at the MAZ (CpG promoter) block for every TF.
Base rows: round 11 DESeq2 ChIP-differential peaks (padj < 0.05, LFC > 1) carrying that ChIP's summit.
- A distal: drop summits within 1 kb of any GENCODE v46 basic transcript TSS, and CpG-island-like summits (summit +-250
  bp GC >= 0.5 and CpG obs/exp >= 0.6). Up to 1,000 per ChIP by LFC, sorted by own ChIP signal (+-250). Tornado raw
  (+-2 kb, 50 bp, CPM, full depth) and imputed (+-10 kb, 1 kb, Mdrop5).
- B motif-anchored: A rows whose summit +-100 bp has a FIMO hit (p < 1e-4) for the ChIP TF's HOCOMOCO v11 motif
  (CTCF_HUMAN.H11MO.0.A, MAZ_HUMAN.H11MO.0.A, ZBT7A_HUMAN.H11MO.0.A, ZIC2_HUMAN.H11MO.0.D, ZN282_HUMAN.H11MO.0.D);
  ZNF777 has no HOCOMOCO v11 model, so its block is skipped. Centre = centre of the best hit. Up to 1,000 per ChIP.
- C high-quality cells: A rows; our 6 TF tracks rebuilt from the top 25% of cells per TF (cells with >= 10 reads) by
  fraction of reads in that TF's own lab MACS2 peaks (q < 0.05) that do NOT overlap the round 11 ChIP region union.
  5' ends from the per-cell read beds (+ strand start, - strand start). Pool unchanged.
- D ratio: A rows; tracks log2((CPM_TF + e) / (CPM_pool + e)) per 50 bp bin after Gaussian sigma 2 bins on both,
  e = the pool's mean flank CPM (1-2 kb) over all rows. Pool = the other 78 TFs' 5' ends pooled.
Per variant: n per block; peak/flank 6x6 of our tracks (centre +-100 bp / flank 1.5-2 kb, block-mean profiles); block
score = log2(centre/flank)_TF - log2(centre/flank)_pool (centre +-100, flank 1-2 kb); own-block rank on that score;
diag-off statistic with all-column-permutation p (6x6: 720; without CTCF: 120; B uses 5 / 4 TFs); summit-group 6x6
(30 groups per block by own ChIP signal; bulk = log2 mean bigWig +-100 bp, ours = log2((C+.5)/(F+.5)) - pool;
Pearson over groups) with the same permutation p. Outputs fig2_tornado_r14{A,A_imputed,B,C,D}; OUT/round13/r14*.tsv.
Script downstream/fig2_qc/r14_variants.py; panel paper_figures/fig2/panels/l_tornado14.py.
