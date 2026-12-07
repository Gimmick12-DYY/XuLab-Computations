# Round 17: TF-specific ChIP sites without DESeq2; ratio tracks (declared 2026-12-07, before any result)
User (16:31-16:33Z): DESeq2 between different TFs anchors on shared promoters (its normalisation assumes most peaks
do not change); "why we use all 78 TF but not the 6 TFs we use?"; "Let's try it and see if we can get some real
signals". ChIP peak sets: ENCODE HEK293 CTCF ENCFF314ZAL; data/{MAZ,ZBTB7A,ZIC2,ZNF282,ZNF777}_HEK293_peaks.bed
(4 of 6 refs are HEK293, ZNF282 GEO HEK293); signal = column 7 (signalValue / fold enrichment), summit = column 10.
Exclusions everywhere: summit within 2 kb of a GENCODE v46 TSS; HOT = summit +-250 bp overlapped by lab MACS2 peaks
(q < 0.05) of >= 40 of our 79 TFs.
- A strict uniqueness: own peak, no peak of the other 5 ChIP sets within 250 bp, distal, not HOT; top 1,500 by col 7.
- B z-score: round 11 union regions (merged 6 ChIP peak sets) that are distal and not HOT; per ChIP log2(rep-summed
  count + 1) z-scored within the ChIP column; assign to TF t if z_t > 1.5 and z_t - max(other 5 z) > 1; top 1,500 by
  that margin; centre = t's summit.
- Centre: best FIMO hit (p < 1e-4) of the TF's HOCOMOCO v11 motif within summit +-100 bp if any (ZNF777: no model,
  summit).
- Control block: 1,000 random (seed 17) HEK293T ATAC union3 peaks (midpoint), distal, not HOT, overlapping none of
  the 6 ChIP peak sets.
- Tracks, +-2 kb at 50 bp: ChIP = CPM bigWig (no ENCODE inputs on Longleaf; inputs not downloaded). Ours, per 50 bp
  bin after Gaussian sigma 150 bp on counts: (i) pool: log2((x_TF + 1) / (x_pool * d_TF / d_pool + 1)), pool = other 78
  TFs; (ii) bg5: all 6 thinned to ZNF777 depth (3 seeds), log2((x_TF + 1) / (mean of other 5 + 1)), seed mean.
  Per-row tornado (pool) and a row-aggregated view (50 groups per block, by own ChIP signal) for pool and bg5. Imputed
  tornado (+-10 kb, 1 kb, Mdrop5).
- Stats, for A and B and both backgrounds: block score = log2(centre/flank) TF - same for the background (centre
  +-100 bp, flank 1-2 kb); own-block rank; diag-off p by all column permutations (720; no CTCF 120); summit-group 6x6
  (30 groups per block, bulk = log2 mean bigWig +-100 bp, ours = score per group) with the same p. bg5 extra null:
  200 random 5-TF backgrounds drawn from the 73 non-panel TFs (thinned the same way), diag-off statistic recomputed.
Outputs fig2_tornado_r17{A,B} (+_agg, _bg5_agg, _imputed, _chiponly); OUT/round13/r17_*. Script r17_specific.py,
panel p_tornado17.py.
