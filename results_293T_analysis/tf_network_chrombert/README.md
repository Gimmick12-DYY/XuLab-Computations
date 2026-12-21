# TF networks from raw pseudo-bulk signal (ChromBERT-style encoding)

Scripts: `/work/users/d/y/dyy12/XuLab/tf_network_chrombert/`
Outputs: `/work/users/d/y/dyy12/XuLab/results_293T_analysis/tf_network_chrombert/` (this folder)
Run date: 2026-10-15. Env: `/work/users/d/y/dyy12/conda/envs/tf_complex` (Python), `cicero` (R for the pmat).

## Inputs
| What | Path |
|---|---|
| Peak x cell matrix (raw, not imputed) | `XuLab/data/TF1000cells.pmat.mtx.rds` (237,450 peaks x 885,203 cells) |
| Cell -> TF | `XuLab/data/TF1000cells.meta.csv` (830,331 pmat cells matched, 79 TFs) |
| Per-TF peaks (peak-present bins) | lab MACS2 fragment calls `/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/TF.<TF>/TF.<TF>_peaks.narrowPeak` |
| ChromHMM-18 (ENCFF071AXS, hg38) | `XuLab/data/HEK293T_chromHMM18.bed.gz` |
| OmniATAC open chromatin (GSE302716 IDR optimal) | `XuLab/data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz` |
| TSS (distance-to-TSS strata) | `XuLab/atac_omniatac/genome/files/tss__ENCFF766FGL.bed.gz` |
| Enrichment-corrected compartment matrix | `XuLab/tf_complex/results_compartment_enrichment_domain_sm2/tf_similarity_genome.tsv` |
| RBBP4 Our Run pairs (k=50, cap 10k, seed 555, 1 Mb, p<=0.05; 20,613) | `XuLab/cobinding/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv` |
| RBBP4 Our Run cliques (359) | `XuLab/cobinding/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv` |
| Wang gold pairs (17,450 .sel) / cliques (355) | `XuLab/cobinding/work/RBBP4_labconns/RBBP4.peak_edges.tsv`, `XuLab/cobinding/results/RBBP4_labconns/cliques.tsv` |
| RBBP4 stage-2 5 Mb pairs (combined, 30,097) | `XuLab/cobinding/work/RBBP4_sweep_k50_i10000_s555_stage2_w5mb/RBBP4.peak_edges.combined.tsv` |
| Other TFs' Our Run pairs | `XuLab/cobinding/work/ourrun_k50/<TF>/<TF>.peak_edges.tsv` (67 TFs) |

## Changes from the brief (read first)
1. **pmat is hg19; everything else is hg38.** GAPDH/ACTB promoters sit on pmat peaks only at hg19 coordinates;
   only 2% of pmat peaks overlap OmniATAC before lifting. pmat bins were lifted with UCSC liftOver
   (`XuLab/downstream/cache/hg19ToHg38.over.chain`): 237,362/237,450 mapped (`inputs/pmat_bins_hg38.bed`).
   After lifting, 53% of RBBP4 q<=0.05 MACS peaks and 60% of ENCODE CTCF peaks hit a pmat bin.
2. **Peaks are the lab's MACS2 fragment calls, not MACS3.** They were run at p<0.01 (no q in the file).
   I used q<=0.05 (column 9). TFs with <500 such peaks used their top 2,000 peaks by p instead:
   EPAS1, HES1, HOXA5, MSX2, NEUROD4, NR1D2, PCGF6, RELA, SETDB1, SOX12, ZNF503, ZNF581, ZNF606, ZNF79.
3. **The 10th-percentile threshold is 0 for every TF.** The pseudo-bulk is so sparse that a median 81%
   of a TF's own peak bins (14% for RBBP4, up to 96%) have zero pmat reads. "Positive" therefore means
   >=1 read, status 2 never occurs, and statuses are 1 vs tertiles 3/4/5 of non-zero CPM
   (`A_encoding/tf_thresholds.tsv`). This makes positivity track cell count (see hub bias).
4. Sensitivity run: the same encoding after downsampling every TF to 1,000 cells (`A_encoding_ds1000/`).
5. Cross-anchor null: the brief's partner shuffle within distance bins, done genome-wide per chromosome,
   called ~97% of TF pairs enriched with none depleted. It breaks local chromatin context. Kept in
   `C_cross_anchor_rejected_chromswap_null/`; replaced by a distance-matched redraw (see C).
6. Only ~70% of Cicero anchor ends (MACS peaks) overlap a pmat bin; unmapped ends drop their pair.
7. EZH2 split: raw co-positive fractions are higher in Polycomb bins for every TF (busier bins), so the
   module is called on lift = P(X+|EZH2+,state)/P(X+|state) (`B_context/EZH2_module_lift.tsv`).

## A. Encoding and networks (`02_encode_network.py`, `A_encoding/`)
- Counts summed per TF over pmat bins, CPM per TF over the lifted bins.
- Threshold = 10th percentile of CPM over bins overlapping the TF's peaks (if 0: smallest non-zero CPM).
  >= threshold: tertiles -> 3/4/5. Below and non-zero: halves -> 1/2. Zero -> 1.
- A1: bins with >=3 TFs positive (206,862). A2: same, also OmniATAC-open (26,470).
- TF x TF Spearman of statuses (tie-corrected) and Jaccard of positive. Mantel: Spearman of upper
  triangles vs the enrichment-corrected matrix, 1,000 TF-label permutations.
- Files: `{A1_cobound,A2_cobound_open}_{spearman,jaccard}.{tsv,png}`, `_pairs.tsv`, `_hub_bias.tsv`,
  `A_report.json`, `status.npz`, `bins_annotated.tsv.gz` (hg38 coords, ChromHMM, TSS distance, open flag).

## B. Context sub-networks (`03_context_shift.py`, `06_summarize.py`, `B_context/`)
- Groups over A1 co-bound bins: ChromHMM collapsed to ActiveTSS (TssA, TssFlnk*), Enhancer (EnhA*, EnhWk,
  EnhG*), Transcribed (Tx, TxWk), PcG_Biv (ReprPC, ReprPCWk, EnhBiv, TssBiv; no BivFlnk in this file),
  Het_ZNF (Het, ZNF/Rpts), Quiescent; RBBP4 anchor vs non-anchor; clique member vs non-clique
  (Our Run and Wang gold).
- shift = 1 - cosine(partner row in group, partner row in complement), self excluded.
- Null: 1,000 label permutations within npos-decile x TSS-distance-decile strata; empirical p, BH per group.
  `shift_over_null` = shift / mean null shift (sparse TFs have large null shifts; rank on this).
- Files per group: `<grouping>__<group>_{shift,spearman,complement_spearman,pair_delta}.tsv`,
  `B_report.json`, `B_summary.json`, `EZH2_module_lift.tsv`, `EZH2_PcG_vs_other.tsv` (raw fractions).
- EZH2: interaction tested with a Woolf test on the EZH2-X odds ratio in Polycomb vs other states.

## C. Cross-anchor network (`04_cross_anchor.py`, `C_cross_anchor/`)
- Anchors mapped to lifted pmat bins; positive = status >= 3 on all bins.
- O[X,Y] = pairs with X+ at one anchor and Y+ at the other, symmetrised (Pa'Pb + Pb'Pa).
- Null (500 draws): keep one random end of each pair and redraw its partner from the same pair set's
  anchor bins on the same chromosome, within the same distance bin (20 log bins). log2 (O+1)/(E+1),
  two-sided empirical p, BH.
- Sets: RBBP4 Our Run 1 Mb, Wang gold, RBBP4 stage-2 5 Mb combined, plus every ourrun_k50 TF with >=200
  mapped pairs (`C_report.json` lists all). Files: `<set>_pairs.tsv`, `<set>_log2OE.tsv`, RBBP4 heatmaps.

## Caveats
- Statuses are dominated by sequencing depth: mean off-diagonal r vs log10 cells = 0.99 (A1).
  The 1,000-cell downsample removes that (0.17) but leaves no complex signal above background.
- Cicero pairs are selected for co-accessibility, so paired anchors share "busy-ness" beyond
  distance-matched partners. Treat broad cross-anchor enrichment (e.g. SOX4 set) with care.
