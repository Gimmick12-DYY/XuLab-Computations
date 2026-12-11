# Round 22: bulk ChIP peaks at p < 1e-5 and q < 1e-2 (user, 2026-12-11)

User: "For the ChIP-seq sorry, we should use p < 1*10^5 and q < 1*10^-2". Read as -log10 p >= 5 and -log10 q >= 2.

## Peak files: MACS3 re-call CANCELLED (user 2026-12-11 15:47: "no need to recall ... we use their IDR score")
Jobs 12808635/12808636 were cancelled. `r22a_callpeaks.py` stays in git as unused. What follows under this heading is the cancelled plan.

## Peak filter used: IDR < 0.01 (`r22a_idr.py`)
- ENCODE IDR-thresholded files: column 5 = min(int(-125 * log2(IDR)), 1000). IDR < 0.01 is the same as score >= 831; the files already pass IDR < 0.05.
- The cap at 1000 (IDR <= 0.0039) means stricter IDR cutoffs cannot be resolved.
- ZNF282 is our own MACS2 call with no IDR. It keeps -log10 p >= 5 and -log10 q >= 2 (all 8,514 pass).
- `strict` uniqueness = against the other 5 unfiltered files.

### Cancelled MACS3 plan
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

## 22c: sparsity matching, and both filters (user, 2026-12-11 15:49)
- Two analyses:
  - `idr6`: IDR<0.01 unique sites from 22b, 6 TFs.
  - `both5`: IDR<0.01 AND column-9 q<0.01 (ZNF282: p/q filter), ZNF777 dropped (225 peaks). Uniqueness is checked against the other 4 both-filtered sets plus ZNF777 IDR<0.01. Same R17A rules otherwise.
- Variants, each with own-first (1,000 resamples) and diagonal p with and without CTCF:
  - unmatched;
  - `depth`: our TFs binomially thinned to the shallowest TF in the analysis, pool scaled to match, 3 seeds averaged;
  - `sites`: blocks downsampled to the smallest block, 3 seeds;
  - `depth+sites`;
  - `groups`: consecutive rank groups within each block, sized so each group holds >= ~20 reads per TF on average (+-250 bp), bootstrap over groups;
  - `groups+depth`.
- Sparsity table: reads per site within +-250 bp (mean, median, zero fraction, block total) per our TF x block, unmatched and depth-matched.
- Render: `fig2_tornado_r22_matched_{idr6,both5}_agg`, depth+sites matched (seed 1) next to ChIP/input.
- Script: `r22c_matched.py`, run after 22b.

## 22d: MAZ distal vs promoter motif sites (user, 2026-12-11 16:23: "MAZ ... has too many binding on the promoters")
- MAZ FIMO (1e-5) sites in HEK293T ATAC union peaks, split into three classes:
  - `distal_nonCGI`: > 2 kb from a TSS and not CpG-island-like (GC > 0.5 and CpG o/e > 0.6 within +-250 bp);
  - `promoter`: <= 2 kb from a TSS;
  - `all`.
- Motif deviation, using the round 21 method with dedup reads:
  - backgrounds `gc_atac` and `gc_cpg_atac`, drawn from the same location class;
  - outputs: MAZ pseudobulk z and rank among 79 TFs, top 5, and per-cell mean z with 95% CI for our 6 TFs.
- Motif-anchored tornado: the round 21 rows with the MAZ block replaced by the top 1,000 unique-motif sites of each class.
  - Report MAZ own-block rank, own-first rate (1,000 resamples), 5x5 p, and MAZ reads per site.
- Script `r22d_maz.py`, runs after round 21.
