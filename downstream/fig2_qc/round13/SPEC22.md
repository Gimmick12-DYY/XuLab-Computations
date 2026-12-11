# Round 22: bulk ChIP peaks at p < 1e-5 and q < 1e-2 (user, 2026-12-11)

User: "For the ChIP-seq sorry, we should use p < 1*10^5 and q < 1*10^-2". Read as -log10 p >= 5 and -log10 q >= 2.

## Peak files
- The five ENCODE HEK293 IDR files (CTCF, MAZ, ZBTB7A, ZIC2, ZNF777) have no p-value: column 8 = -1.
- ZNF282 (our MACS2 call on GSE SRR5197098/9) has p and q, and every peak already passes.
- So all 6 are re-called with MACS3 3.x (cistopic env), giving one consistent set.
- Settings:
  - ChIP: replicates pooled (round 11 SAMPLES), BAMPE when all files are paired, otherwise BAM.
  - Control: CTCF uses ENCSR000DTV; MAZ, ZBTB7A, ZIC2 and ZNF777 use the HEK293 GFP control ENCFF757KLZ; ZNF282 has no control.
  - Call: `-g hs -q 0.01`, then keep -log10 p >= 5 and -log10 q >= 2.
- Report n per ChIP: original file, MACS3 q<0.01, and filtered. Script: `r22a_callpeaks.py`.

## Analysis (`r22b_filtered.py`, runs after 22a and round 21)
1. R17A unique sites from the filtered peaks.
   - Same rule as round 17 A: unique (no other ChIP peak within +-250 bp), TSS > 2 kb, not HOT (>= 40 of our 79 TFs), top 1,500 by signalValue, motif-centred, plus the same ATAC control block.
   - `filtered`: uniqueness against the other 5 filtered sets.
   - `strict`: uniqueness against the other 5 filtered sets, plus their full MACS3 q<0.01 calls, plus the original files.
2. Tornado for current R17A, filtered and strict, on the same code.
   - Raw reads, R17 pool78 score, own rank, bootstrap own-first (1,000 resamples), diagonal p with and without CTCF.
   - Bulk ChIP/input centre-flank per block.
   - Aggregated renders: `fig2_tornado_r22_{current_R17A,filtered_R17A,strict_R17A}_agg`.
3. Round 21 motif-anchored rows: all rows vs only the motif sites inside that TF's filtered ChIP peaks, scored the same way.
   - Renders: `fig2_tornado_r22_motif_{all,in_own_filtered_peak}_agg`.
