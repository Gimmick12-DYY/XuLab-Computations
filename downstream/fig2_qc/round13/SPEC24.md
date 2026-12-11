# Round 24: shared-region differential peaks (ChIP union x raw union), DESeq2 both ways, tornados

Request (2026-12-11): union the 6 ChIP peak sets, union our 6 raw peak sets, keep only regions present in both, then DESeq2.

1. ChIP union: the 6 bulk ChIP peak sets after the user's filter (round 22a, r22_idr/{TF}_filtered.narrowPeak):
   ENCODE IDR<0.01 (col5>=831) for CTCF/MAZ/ZBTB7A/ZIC2/ZNF777; ZNF282 MACS2 p<1e-5 & q<0.01. chr1-22,X.
2. Raw union: our 6 raw MACS2 peak sets (TF.{TF}_peaks.narrowPeak, Stage 1 setting q<=0.05, col9>=1.30103).
3. Shared regions: pool all intervals of both unions, merge overlapping intervals; keep merged regions that contain
   at least one ChIP peak and at least one raw peak (of any of the 6 TFs); drop blacklist. Report counts at each step,
   width quantiles and per-TF contribution. Per region keep each TF's strongest ChIP summit and raw summit.
4. DESeq2 on the shared regions, design ~ChIP (6 levels), contrast = TF minus mean of the other 5, ashr shrinkage.
   Hit = padj<0.05 & shrunk LFC>1 (as round 11); also padj<1e-5 & LFC>1.
   a) ChIP: rep1+rep2 BAMs (round 11 sample table), 5' ends MAPQ>=30, median-of-ratios size factors.
   b) Our raw: per TF the cells split into 3 random groups (seed 2026), fragment 5' ends; poscounts size factors.
   Report dispersion median and hits per TF (round 9b: dispersion ~31 and 0 hits on our full data).
5. Tornados, R17A style: blocks = each TF's hits (a region hit by >1 TF goes to the TF with the largest LFC), top 1,500
   by padj, + the R17A ATAC control block. Rows centred on the TF's ChIP summit (forward) or raw summit (opposite),
   other summit or region midpoint as fallback. Score = our TF minus 78-TF pool, log2 centre/flank (±2 kb, 50 bp bins);
   own-first = 1,000 bootstrap resamples; diagonal permutation p with and without CTCF (blocks with <5 rows left out).
   Forward (chipdiff): bulk ChIP/input + our raw + imputed Mdrop5 (79-TF pool, ±10 kb 1 kb bins).
   Opposite (rawdiff): bulk ChIP/input + our raw.
   Outputs: round13/r24/*, paper_figures/fig2/output/fig2_tornado_r24_{chipdiff,rawdiff}(_agg), r24_summary.tsv.
