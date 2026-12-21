# CTCF promoter false positives in single-cell CTCF data (2026-10-19)

Question (Ming): promoter bins with strong ATAC and >=10 reads in single-cell CTCF,
but no bulk CTCF ChIP peak. How many are there in our data, what are they, and which filter removes them?

Scripts: `/work/users/d/y/dyy12/XuLab/ctcf_promoter_fp/` (01 counts, 02 FIMO, 03 analysis, 04 figures, 05 hub cores).

## Inputs (all hg38)
- Single-cell reads: `/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.<TF>.bed.gz`, 79 TFs. Each entry is one
  single-end read (+ strand = full read span, - strand = 1 bp), so there are no insert sizes. Reads are binned to 1 kb by
  their 5' end. CTCF: 791,460 reads from 10,410 cells. This is the same data as `data/CTCF_bin1000_mtx.rds`
  (an RData file: 3,031,053 bins x 10,410 cells, 791,386 reads; checked). hg38 was checked at GAPDH.
- Promoters: ENCODE GENCODE v29 protein-coding TSS file `atac_omniatac/genome/files/tss__ENCFF766FGL.bed.gz`
  (19,899 genes; 19,804 kept after dropping genes NCBI types as non-coding and those off chr1-22/X/Y), TSS +/-1 kb, which gives 53,379 bins.
- ATAC: `data/HEK293T_ATAC_union3.bed.gz`, plus the OmniATAC pooled fold-change bigWig (caper run 70bfc7e8).
- Bulk CTCF: majority2of3 consensus, ENCFF314ZAL (`data/CTCF_HEK293_peaks.bed`), GSE103651, and 293T-con1 p-value peaks.
  A bin counts as bulk-negative only if it overlaps none of the four sets, each padded 500 bp.
  For scoring, the truth set is consensus bins. Bins called by only some sets are left out of scoring.
- Motif: FIMO genome-wide with JASPAR MA0139.2 (the JASPAR 2024 version of MA0139.1), p<1e-4, hg38 0-order background.
  This gives 1.52M hits, and 35% of all 1 kb bins contain one, so the motif is a soft filter.
- hg38 blacklist bins are excluded.

## Step 2: counts (`results_minreads*/step2_*.tsv`)
| min CTCF reads | promoter & ATAC & bulk-neg (Ming set) | same, >=N reads from one cell | promoter & ATAC & bulk consensus | genome bulk-neg | genome consensus |
|---|---|---|---|---|---|
| 2  | 342 | 40 | 4,084 | 92,348 | 12,107 |
| 3  | 150 | 5  | 2,786 | 17,499 | 6,026 |
| 5  | 15  | 0  | 1,145 | 801    | 1,766 |
| 10 | **0** | 0 | 104  | 5      | 124 |

- **Ming's set (>=10 reads) is empty in our data.** Only 339 bins genome-wide reach 10 CTCF reads, and all but 5 of them overlap a
  bulk CTCF set (96% are consensus). No cell gives more than 7 reads to any bin, and the median is 1 read per contributing cell.
- Counting by whole promoter window (TSS +/-1 kb, summed over 2-3 bins): 0 bulk-negative genes reach >=10 reads, against 774 consensus genes.
- Ming's data must be deeper or defined differently, so I diagnosed the >=3-read version (150 bins) instead.

## Step 3: diagnostics (`results_minreads3/step3_diagnostics.tsv`, `fig_diagnostics.png`, `fig_per_tf_signal.png`)
| group | n | # other TFs with bin in their top 1% (median) | log2 CTCF / pooled 78 TFs | CTCF motif | OmniATAC FC | reads per cell |
|---|---|---|---|---|---|---|
| Ming-style FP (>=3) | 150 | 8 | 1.37 | 79% | 1.7 | 1.0 |
| true CTCF promoter bins (>=3) | 2,829 | 26 | 0.90 | 88% | 4.3 | 1.0 |
| true CTCF distal bins (>=3) | 3,197 | 10 | 1.39 | 91% | 3.0 | 1.0 |
| true CTCF promoter bins (>=10) | 104 | **48** | 1.18 | 89% | 5.5 | 1.05 |

- (a) Pan-TF background is real, but it sits at the *strongest bulk-positive* CTCF bins. At the 104 bins with >=10 reads,
  CTCF is only about 2.3x the pooled other-TF signal, and those bins are in the top 1% for a median of 48/78 other TFs.
  Most of the 150 bulk-negative promoter bins are low-count and not pan-TF: only 2/150 are in the top 1% for at least half the TFs.
  A few, such as CHIC1, PATZ1 and the H2BC11 histone promoter, are classic HOT bins with no motif.
- (b) The motif is depleted in the FP set (79% vs 88-91%). Bulk-negative ATAC promoter bins with only 1-2 reads give 68%.
- (c) PCR duplicates and single-cell artifacts don't explain these bins. Every read comes from a different cell, and dedup removes about 3% of reads.
- (d) Fragment lengths aren't available, because the data are single-end reads.
- (e) ATAC is *weaker* at FP bins (FC 1.7) than at true CTCF promoters (4.3). Correlation of log CTCF CPM with log ATAC across the genome: r = 0.25.

## Step 4: filters (`filter_metrics_ranking_summary.tsv`, `filter_metrics_calls_summary.tsv`, `fig_pr_curves.png`)
Ranking against bulk consensus bins:
| score | AUROC genome | AUPRC genome | AUROC promoter | AUPRC promoter | AUPRC ATAC-union |
|---|---|---|---|---|---|
| (i) raw CTCF | 0.660 | 0.089 | 0.798 | 0.622 | 0.655 |
| (ii) enrichment vs pooled 78 TFs (Poisson) | 0.639 | 0.036 | 0.725 | 0.429 | 0.602 |
| (ii) same, equal weight per TF | 0.640 | 0.036 | 0.728 | 0.438 | 0.603 |
| (ii) same, STAG2/ZNF143/MAZ removed from background | 0.639 | 0.035 | 0.725 | 0.429 | 0.602 |
| (iii) ATAC residual | 0.446 | 0.023 | 0.628 | 0.334 | 0.584 |
| **(iv) motif required, ranked by raw** | **0.795** | **0.122** | 0.794 | **0.624** | **0.730** |
| (v) enrichment + motif | 0.789 | 0.068 | 0.759 | 0.485 | 0.700 |
| (v) residual + motif | 0.739 | 0.047 | 0.715 | 0.400 | 0.673 |

Call rules at >=5 reads (precision is against consensus bins; FP removed / TP kept use the >=5 sets):
- raw >=5: genome precision 0.69, promoter 0.960.
- motif & raw >=5: genome 0.75, promoter 0.965. Removes 20% of Ming-style bins and keeps 89.5% of true promoter bins.
- ATAC residual z>=2 & raw >=5: genome 0.52. Removes 20% of FP bins but keeps only 43% of true promoter bins.
- Enrichment at q<0.01: 2 bins genome-wide. The test has no power at 1 kb with 0.8M reads, because true sites carry about 10 reads over a background of about 4.
- Removing the cohesin/ZNF143/MAZ co-binders from the background changes nothing (RAD21 and SMC3 aren't in the panel).

**Recommendation: (iv) require a CTCF motif in the bin, on top of the read threshold.**
- It is the only filter that improves on raw counts everywhere: genome AUPRC 0.089 to 0.122, ATAC-union AUPRC 0.65 to 0.73.
- It removes the HOT promoter bins that lack a motif (e.g. CHIC1, PATZ1) and costs about 10% of true sites.
- Background subtraction and ATAC regression *hurt*. In this assay, real CTCF sites are open and are picked up by every TF,
  so removing shared signal removes true sites first.
- If Ming has deeper data where >=10-read bulk-negative promoters exist, the other-TF enrichment test is worth re-checking
  there, at peak or region level rather than per 1 kb bin. With our depth it is underpowered.

## Step 5: example loci (`results_minreads3/fig_example_*.png`)
- CHIC1, chrX:73,563,000: strong ATAC peak, no bulk CTCF, no motif. The bin is high in most of the 78 TFs, i.e. pan-TF.
- PATZ1, chr22:31,347,000: same pattern.
- DRC3, chr17:17,972,000: bulk-CTCF-positive promoter with a motif, for contrast.

## Hub cores add-on (`hub_cores/`)
anchor_hub_cores.tsv was not found on Longleaf. I used the fallback list of cores with >=10 TFs instead
(82 distinct entries as supplied; `hub_cores_ge10tfs_fallback.bed`), not the full set of 543.
- Ming-style FP bins (>=3 reads) inside cores: 0 of 150.
- Cores overlapping any bulk CTCF set: 56/82 (consensus: 25). Bulk-negative cores: 26/82.
- CTCF reads at the cores are low: fold vs the other TFs is about 0.1-0.7 at the top cores, and CTCF passes enrichment at only 5/82.
- Every core has >=3 reads for 55-67 of the 79 TFs, so these are HOT regions.
- Other-TF background filter (leave-one-out pooled, Poisson q<0.05, >=3 reads): 73/82 cores still have >=5 TFs passing (median 9).
  But the passing TFs are the same everywhere: E4F1 at 56 cores, DR1 49, THAP6 41, HOXC9 39, SOX4 39.
  That is a property of each TF (how promoter- or HOT-biased its library is), not core-specific binding.
- Requiring the fold to be >=2x that TF's own median across cores leaves **17/82 cores with >=5 TFs** (median 2 per core).
- TFs that survive at the top 10 cores (core-specific rule):
  - core1 TRAFD1, HOXC4, MEF2D, SREBF2
  - core2 FOXJ3, SREBF2
  - core3 FOXK1, NRF1
  - core4 FOXK1
  - core5 SREBF2, FOXK1, FLYWCH1, POGK
  - core6 SREBF2
  - core7 none
  - core8 ZIC2, ADNP
  - core9 HOXA5
  - core10 none
  - Full lists, including the plain enrichment rule: `hub_cores_tf_filter.tsv`.
- The motif filter can't be applied to the other TFs: there are no validated motifs for most of the panel.
