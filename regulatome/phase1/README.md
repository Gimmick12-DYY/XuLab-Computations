# Phase 1: X-Atlas/Orion HEK293T CRISPRi knockdown status for the 79 panel TFs

Source: FigShare 10.25452/figshare.plus.29190726 (file list: figshare_files.tsv) and the
Hugging Face mirror Xaira-Therapeutics/X-Atlas-Orion (file list: hf_tree.json).

## Downloaded (/work/users/d/y/dyy12/XuLab/data/x_atlas_orion/, 97 MB total)
- guide_library.csv (3.6 MB, md5 OK)
- HEK293T_filtered_guide_calls_per_cell.csv.gz (91 MB, md5 OK)
- HEK293T_filtered_dual_guide_cells.h5ad.md5
- hf_sample/: gene_metadata.parquet, HEK293T_Batch72.parquet (6 MB, schema check)

NOT downloaded: HEK293T_filtered_dual_guide_cells.h5ad (350 GB, over the 300 GB cap).
FigShare has no DE tables, pseudobulk, or phenotype-classifier q-values ("all cells" h5ads
are still unreleased), so `paper_classifier_q` = not_released.

## Knockdown (instead of the h5ad)
stream_kd.sbatch (Slurm array, 12 x 1 CPU, 12 GB) streamed the 223 HF HEK293T parquet batches
(79.7 GB, the same cells as the h5ad). Each batch went to a temp file that was deleted after
processing. Only the panel-TF and Non-Targeting cells were kept, with counts of the 81 panel genes
-> kd_stream/ (101 MB; plain TSV despite the .gz name).
summarize_kd.py: knockdown_pct = 1 - mean CP10k(target, perturbed cells) / mean CP10k(target,
NTC cells from the same GEM batches); one-sided Mann-Whitney test, BH q over the 81 genes.

## Panel names
HP1 -> CBX1, CBX3, CBX5 (all three were tested); ZUFSP -> ZUP1 (current HGNC symbol). All 81 symbols
are in the library, and all are perturbed in HEK293T.

## Result (panel_tf_xatlas_status.tsv)
- 79/79 TFs are present. Each has one guide pair (2 sgRNAs), except E2F3, HOXB6, HOXB8, HOXD10, SOX4, STAG2,
  ZBTB7A and ZNF768 (2 pairs, 4 guides), so every TF meets ">= 2 guides".
- 74/79 pass (knockdown q < 0.05, >= 2 guides). Failing: EPAS1, NEUROD4 (not expressed in
  HEK293T), SRCAP (no knockdown), ZBTB40, ZNF606.
- Caveats: cells < 50 for GLYR1 (19), CBX3 (18), SREBF2 (18), ZNF367 (45). NR1D2 is borderline
  (q = 0.047, 16% knockdown). The paper-classifier filter could not be applied.
