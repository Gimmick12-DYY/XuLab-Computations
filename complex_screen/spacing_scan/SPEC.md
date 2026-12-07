# Spacing / orientation scan on the frozen v2 candidates: frozen spec (v2, 2026-12-07)

**v2 scope change (user, 2026-12-07, before any scan ran):** the full 1,198 list is not scanned. Run only the
v2 candidates with structural support: AF3 5-seed strong/weak OR Boltz strong/weak (union, 128 pairs),
independent of the motif step. Comparison set: v2 candidates without structural support, matched 1:1 per
decile of log10 co-bound windows (same seed). Positive controls kept: NFYA-RBBP4, FOXK1-MLX, HOXD10-SREBF2,
MLX-MSX2 (the CAP-SELEX ones are underpowered: 1, 0 and no windows with both motifs, see capselex/).
Item 7 below describes the v1 control set and applies only with `--scope all`. Everything else is unchanged.

Written and committed before the run. Any change to a rule below needs a new spec version and a note of why.

Source: Yutian's `tf-spacing-analysis` (scan_hpc.py and helpers), received 2026-12-07. The core test is hers.
This folder replaces her scripts for our runs; her original zip stays with her.

## What the test asks
For a TF pair, among co-bound summit windows (201 bp) that hold motif A and motif B, is one orientation x gap
(+-1 bp) more common than when B sites are swapped between windows? A and B are the pair's shared-motif
families from the lookup table (route B in her pipeline), not CAP-SELEX motifs. It is a screen for sequence
grammar at co-bound sites. Every call is **exploratory** unless replicated (item 6).

## Inputs
- Pairs: `candidates_frozen_v2.tsv`, candidate == True (1,198). Positive control: NFYA-RBBP4 (tandem CCAAT,
  gap 21, from her run and ENCODE check); run but kept out of every comparison.
- Matched control set (item 7).
- Peaks: lab MACS2 peaks `TF.<TF>_peaks.q005.narrowPeak` (hg38). TFs with empty files (MSX2, ZNF503, ZNF79)
  are skipped; their pairs are listed as untestable.
- Genome: UCSC hg38, soft-masked (`downstream/cache/hg38.fa`). RepeatMasker: UCSC `rmsk.txt.gz` (hg38).
- Motifs: HOMER known library (homer 5.1) and HOCOMOCO v11 full, the matrices behind the lookup's
  known-motif sets. De novo rows are skipped, as in her run.

## Fixes to her code (approved list)
1. **Background.** MOODS calls motifs against the pair's own co-bound base composition (strand-symmetric),
   not a fixed AT-rich background. The swap null permutes B sites only within GC quintile x CpG o/e tercile
   strata of the same set. GC / panel-background families are kept and modelled, not dropped
   (`gc_family` column: core GC >= 0.75).
2. **Double counting.** Overlapping summit windows of a TF are merged (one window per cluster, highest
   signal kept). Overlapping hits of one motif in a window collapse to the best hit (this also merges the
   two strands of palindromes). For a family paired with itself, AB_same and BA_same are one test.
3. **Repeats.** Windows overlapping RepeatMasker Simple_repeat, Low_complexity or Satellite are dropped,
   as are windows more than 50% soft-masked and windows whose identity at any period 2-40 bp reaches 0.6
   (unannotated tandem arrays). Hits get a tandem flag: median identity at the arrangement's period over the
   contributing windows >= 0.45 (same-strand arrangements). This replaces her 3-ZNF list.
4. **Motif rows for any pair list** (`select_motifs.py`), from the full 3,081-pair lookup:
   gate 1 BH q < 0.01 on max(p_a, p_b) over every row of the full lookup; gate 2 rank_pct_max <= 0.25;
   one matrix per family (lowest p_both); Codebook artefact words dropped (similarity >= 0.8) unless the
   family is the pair's own motif; own motifs first, then p_both; families with similarity >= 0.8 to a
   better-ordered family collapsed; at most 12 families per pair. These rules are per pair, so a pair's
   motif rows do not change with the list. No hard-coded paths: all paths go to `RUN/config.json`.
5. **Gates and BH scope (fixed now).**
   - Grid: orientations AB_same, convergent, BA_same, divergent (3 for self pairs) x gaps 1-29 (+-1 bp).
     Gap 0 is not callable (decoys pass there 10-30x more often in her calibration).
   - MOODS p < 1e-3; 500 stratified swap permutations; p = binomial tail around the null mean (hers).
   - **BH within each pair**, over all its callable tests (every family combination x orientation x gap).
     A pair's calls therefore do not depend on which other pairs are in the run.
   - A hit needs: q_pair < 0.05, observed >= 10 windows, fold >= 1.5, local maximum within +-2 bp,
     contrast >= 1.5 vs the median 3-8 bp away (her peak-shape filter).
   - Decoys: column-shuffled B for every 4th non-self combination. Per-hit empirical FDR within its
     calibration class (windows with both motifs: 0-300, 300-1,000, 1,000-3,000, > 3,000); a class needs
     >= 30 decoy combinations. Gate: emp_fdr <= 0.1. Decoys of candidates and controls are pooled.
   - Artefact: enriched (fold >= 1.2, p < 0.05, 1,000 permutations) in both the A-only and the B-only
     windows -> `flagged_artefact` (her step-7 rule).
   - Status order: flagged_artefact, candidate_satellite_like (tandem flag), undercalibrated,
     not_passing_decoy_fdr, candidate.
6. **Supported** = a `candidate` arrangement replicated in ENCODE ChIP-seq of both TFs in one other cell
   line (same test, same motifs, the arrangement fixed in advance, fold >= 1.5 and p < 0.05 by permutation,
   Holm across the replication tests). The cell line is always named; HEK293 counts as another line and is
   labelled as such. Everything else stays `exploratory`.
7. **Matched controls.** 300 pairs from the 3,081 with best correlation percentile < 0.75, not candidates,
   not known, with >= 2 motif families and >= 1 co-bound window; sampled 30 per decile of the candidates'
   log10 co-bound window count (seed 20261207). Comparison: share of pairs with >= 1 candidate arrangement,
   candidates vs controls (Fisher), and the same for the 39 triple-support pairs and the 15 AF3-strong ones.

## Outputs (RUN/results)
`pairs_summary.tsv`, `hits.tsv`, `null_calibration.tsv`, `candidate_vs_control.tsv`, `summary_counts.tsv`,
`tests_q005.tsv.gz`; the Fig 4 spacing columns come from `hits.tsv` via `fig4_spacing.tsv`.
