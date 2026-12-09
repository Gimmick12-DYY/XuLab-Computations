# m68 Stage 1 on the centred 1.25x fold-change benchmark (2026-12-09, written before any number)

User choice (decision card, 2026-12-09 18:58Z): "Centred, 1.25x up or down". This is now the Perturb-seq benchmark and the Stage 2 main label, replacing the literal and symmetric 1.5x rules.

Definition: FC = (knockdown mean CP10k in the TF's top-25% sgRNA cells + 0.1) / (GEM-weighted control mean CP10k + 0.1), units combined as m57 (mean of log2 over units), own gene removed, 11,228 Stage 1 genes (OK mask). Centred FC = FC / that TF's median FC over its OK genes. Target if centred FC >= 1.25 (up) or <= 1/1.25 (down).
Check before any table: 98,222 targets, median 1,368 per TF, 24,988 in both with the 183,470 Stage 1 links (m67 sheet C_versions); stop if not reproduced.

Table: targets, median per TF, in both, precision, recall for all 63 TFs, the 43 development and 20 held-out (split_v1, m64 tf_folds.tsv) TFs; either / up only / down only; share of all pairs that are targets and share linked; per-TF sheet. Output out/stage1_fc125_centred_table.xlsx. Stage 2 runs in m64 (Amendment 2).
