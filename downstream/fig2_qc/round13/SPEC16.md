# Round 16: truly specific ChIP peaks (declared 2026-12-07, before any result)
User (16:22Z, 16:26Z): "why didn't the GC-rich promoters highly shared with each other" / "the differential peaks aren't
really that differential tbh". Round 11 DESeq2 fit and counts reused (no refit). Union regions = round 11 regions.tsv
(107,611 merged peaks of the 6 ChIPs); "ChIP j called" = j has a summit in the region.
1. Diagnose the round 11 set (padj < 0.05, LFC > 1) per ChIP: shrunken LFC quantiles; number of the other 5 ChIPs that
   called a peak there (k_called = 0..5); number of the other 5 whose normalised ChIP count (median-of-ratios size
   factors, rep mean) is >= that ChIP's median at its own called regions (k_signal = 0..5); promoter share (summit
   within 1 kb of a GENCODE v46 TSS); CpG-island-like share (summit +-250 bp GC >= 0.5, CpG o/e >= 0.6); HOT share.
2. HOT: no published hg38 HOT set is downloaded (downloads need the user's own approval). HOT = region overlapped by
   lab MACS2 peaks (q < 0.05) of >= 40 of our 79 TFs; the 6-ChIP call count is reported alongside.
3. New sets per ChIP: padj < 0.05, shrunken LFC >= 2, own ChIP called, none of the other 5 ChIPs called, not HOT;
   ranked by shrunken LFC, top 1,000 (all if fewer). 3a "specific": also distal (not promoter, not CpG-like).
   3b "specific_withpromoters": promoters kept. Same diagnostics as 1.
4. ChIP-only tornado, round 11 set (top 1,000 by LFC) vs 3a, 6 bulk ChIPs, +-2 kb.
5. On 3a and 3b: tornado of bulk ChIPs + our TF minus 78-TF pool (CPM, diverging); imputed tornado on 3a; 14A
   evaluation (peak/flank, pool score, summit-group 6x6; own rank; diag-off permutation p with and without CTCF).
Outputs fig2_tornado_r16_specific (+_withpromoters, _imputed), fig2_r16_chip_only_old_vs_new; OUT/round13/r16_*.
Script downstream/fig2_qc/r16_specific.py; panel paper_figures/fig2/panels/o_tornado16.py.
