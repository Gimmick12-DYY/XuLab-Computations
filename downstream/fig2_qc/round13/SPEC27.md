# Round 27 (user + PI 2026-12-21 00:10Z): reverse direction with loose, NON-exclusive site selection; our raw AND imputed
Written and committed before any number. Sites chosen from OUR data; judged ONLY on bulk ChIP (our own columns are high by selection).
No exclusivity anywhere: a site may sit in several TF blocks (no assign-to-max, no "none of the other 5", no HOT filter). Blacklist removed.
RAW (r27_reverse.py raw Lk): candidates = that TF's lab MACS2 peaks q<=0.05 (col 9 >= 1.30103), centred on the summit.
  Score = log2((CPM_TF + 1) / (CPM_pool + 1)), reads (5' ends) within +-250 bp; CPM_pool = other 78 TFs pooled, per million pooled reads.
IMPUTED (r27_reverse.py imputed Lk): 1 kb Mdrop5 bins genome-wide, bin in the top 5% of that TF's own imputed signal.
  Imputed = fraction of cells, each of the 79 TFs scaled to mean 1 over mask bins; score = log2((TF + .05) / (mean of the other 78 + .05)).
Levels: L1 fold >= 1.5 (score >= .585); L2 fold >= 1.2 (score >= .263) = MAIN; L3 no fold filter. Cap: top 2,000 per TF block, by score
  (L1, L2) or by own signal (L3); ties random (seed 2727).
Overlap report per TF and level: n; % of sites shared with >= 1 other block (raw: summits within 250 bp; imputed: same bin); 6x6 Jaccard =
  shared / (nA + nB - shared), shared = mean of the two one-way counts; % with own bulk ChIP peak and with any of the 6 (Fig 2 reference
  peaks; raw: summit +-250 bp overlaps, imputed: bin overlaps).
Tornado (r24e run(); +ATAC control block): bulk ChIP/input x6, our raw x6 (TF / 78-pool), imputed x6. Centre +-100 bp for raw sites,
  whole 1 kb bin for imputed bins; flank 1-2 kb. Readouts on bulk ChIP: own-first (1,000 site bootstraps), diagonal permutation p with and
  without CTCF; per TF own block minus mean of the other 5 blocks, p = 1,000 shuffles of row labels. Main = L2; L1 and L3 supplementary.
Outputs: paper_figures/fig2/output/fig2_tornado_r27_reverse_{raw,imputed}_{L1,L2,L3}(_agg), round13/r27/r27_summary_*.tsv.
Amendment (before any ChIP number; first submission failed: module not loaded in jobs, bedtools missing -> blacklist and peak overlap silently empty):
shell calls now use pipefail; jobs source the module system. Added: % of ALL passing candidates (before the 2,000 cap) shared with another TF's candidates.
Round 28 (user 2026-12-21 01:53Z: "all the regions included have been shared by at least 2 TFs"), `r27_reverse.py <arm> <level> shared`:
a site enters a TF block only if it is also a candidate site of at least one other of the 6 Fig 2 TFs (raw: another TF's lab q<=.05 peak summit
within 250 bp, before any fold filter; imputed: the bin is in the top 5% of at least 2 of the 6 TFs). Main = no fold filter (L3), top 2,000 by
own signal; variant = fold >= 1.2 (L2). Readouts as round 27. Outputs fig2_tornado_r28_shared_{raw,imputed}(_fc12)(_agg).
