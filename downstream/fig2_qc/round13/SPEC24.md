# Round 24: shared-region differential peaks (ChIP union x raw union), DESeq2 both ways, tornados

Request (2026-12-11): union the 6 ChIP peak sets, union our 6 raw peak sets, keep only regions present in both, then DESeq2.

1. ChIP union: the 6 ORIGINAL unfiltered bulk ChIP peak files, the same ones round 11 regions.bed used (r13_common PEAKS;
   CTCF = ENCODE ENCFF314ZAL). No IDR filter (user change 2026-12-11 20:20Z). chr1-22,X.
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
6. (user 2026-12-11 20:33Z) Opposite direction with our IMPUTED data, since our raw DESeq2 gave CTCF 103 and 0 for the
   others: r24f_imputed_opposite.py. No DESeq2 (imputed values are not counts). Per region and TF the imputed Mdrop5 value
   (max over covered 1 kb bins), each TF scaled to mean 1 over the shared regions; score = log2((TF+0.05)/(mean other 5+0.05));
   candidates score > 0, exclusive by highest score, top 500 per TF (main) and top 1,000 (variant);
   counts at score > 0 / 0.5 / 1 / 2 reported. Readouts: bulk ChIP own-block diagonal p (main), our raw
   and imputed own-first. Output fig2_tornado_r24_imputeddiff(_top1000)(_agg), r24f_hits.tsv, r24f_summary.tsv.
