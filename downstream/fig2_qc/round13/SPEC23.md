# Round 23: 21-TF specificity test (user, 2026-12-11 16:28: "should we check all of them to do a tornado specificity test?")

## Peaks
Source: `data/benchmark_alternatives/`, the m71 inventory at f6224c3. Read only.

21 TFs: CTCF, EZH2, FOXK1, GLYR1, HP1, MAZ, MBD3, MLX, PCGF6, RBPJ, RELA, SETDB1, WIZ, ZBTB7A, ZIC2, ZNF143, ZNF282, ZNF644, ZNF768, ZNF777, ZNF79. NFYA is out (in vitro only).

One set per TF:
- The 6 Fig 2 references keep their round 22 sets (ENCODE IDR < 0.01; ZNF282 own MACS2 p < 1e-5 and q < 0.01), for continuity with rounds 11-22.
- ENCODE (ZNF768, SETDB1): IDR < 0.01 (column 5 >= 831).
- ChIP-Atlas: bed05 files, already MACS2 q < 1e-5. This is stricter than the ENCODE rule, so thresholds are mixed.
- ZNF79: Imbeault 2017 HEK293T ChIP-exo, MACS1.4 peaks, -10 log10 p >= 50, lifted hg19 -> hg38.
- Only untreated or control samples are used. Excluded: TNF/GOX time points (RELA), PKM KD (MLX), TDG KO/mutant (MBD3), K27M and time course (EZH2), dTAG (ZNF143), FBXO42 KO/mutant (RBPJ).
- Choice: HEK293T where available (ZNF143, MBD3 GSE102945, ZNF79, ZNF282), otherwise most peaks passing. Cell line labelled per TF.
- Every candidate file is checked with `gzip -t` and its line count. Inventory: `r23_inventory.tsv`. Chosen sets are copied to `round13/r23_peaks/`.

## Sites
- Unique: no other of the 21 chosen sets within +-250 bp.
- TSS > 2 kb.
- Not HOT (>= 40 of our 79 TFs).
- Top 1,500 by signal, summit-centred.
- Plus the round 17 ATAC control block.
- Domain marks: EZH2, SETDB1, HP1, PCGF6, and any set with median width > 2 kb. These are run but reported separately.

## Readouts
- Our 21 TFs, raw reads, R17 score (centre-flank minus pool of the other 78).
  - Unmatched, and depth-matched (binomial thinning to the shallowest of the 21; 3 seeds averaged).
- 21 x 21 block scores.
- Own-first rate: 1,000 resamples, over blocks with >= 20 sites.
- Diagonal-minus-off-diagonal permutation p (20,000 permutations) in four versions:
  - all;
  - no CTCF;
  - sharp only;
  - sharp, no CTCF.
- Bulk ChIP column = peak presence (no signal tracks).
- Motif deviation for the 11 TFs with a HOCOMOCO v11 motif: GC x CpG o/e x ATAC matched background, rank among 79, 11 x 11 diagonal p.

## Outputs
- Renders: `fig2_tornado_r23_21tf(_agg)`, `fig2_r23_motifdev`.
- Tables: `r23_*.tsv`, `r23_log.txt`.
- Script: `r23_21tf.py`.

## Change after first run (job 12814324 failed at the score table, a block-indexing bug)
- The ATAC control column is now scored alongside the 21 blocks.
- Depth matching uses the shallowest *sharp* TF. SETDB1 (a domain mark) has only 63,664 reads, and thinning everyone to that depth would discard most of the data.
- The unique-site rows from the first run are reused (`r23_rows.tsv`).
