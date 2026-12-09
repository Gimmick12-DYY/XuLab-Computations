# m67 fold-change cutoff distribution (2026-12-09, written before any number)

User: the literal 50 % rule (up >= 1.5x or down <= 0.5x) gives 1,859 targets, median 10 per TF: "That's too little right? Can you get me a distribution so that I can judge on the cutoff".

Fold change: the m50 / m57 / m65b measure. log2FC = mean over the TF's knockdown units of log2((mean CP10k in top-25% sgRNA cells + 0.1) / (GEM-weighted control mean CP10k + 0.1)); 63 TFs x 11,228 Stage 1 genes (OK mask, own gene removed). Stage 1 links = 183,470 (m57 q <= 0.05, promoter + ABC + 10 kb).

1. Histogram of log2FC over all OK TF x gene pairs and over the linked pairs, each as share of its pairs, log y; lines at up 1.1, 1.2, 1.3, 1.5, 2 and down 1/1.1 ... 1/2, plus 0.5 (literal down). Ticks labelled as fold (0.5x, 0.67x, 1x, 1.5x, 2x).
2. Bar chart in the m55 median_genes_per_TF_by_score form: x = cutoff c in {1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2}, y = median targets per TF over 63 TFs, up (>= c) and down (<= 1/c) side by side, value above each bar.
3. Workbook: per cutoff and direction (up, down at 1/c, either) plus literal rule: total targets, median / mean / min-max per TF, TFs with >= 10 and >= 50, share of all pairs, in both with Stage 1 links, precision, recall; percentiles of log2FC (1, 5, 25, 50, 75, 95, 99 %) for all and linked pairs; per TF x cutoff counts.
4. (add-on, separate script) Noise reference: per TF, 10 draws of control cells with the same number and GEM composition as its knockdown cells; fold change of the drawn cells against the remaining controls of those GEMs; median genes per TF passing each cutoff by chance. Grey bars in a second version of figure 2; columns in the workbook.

Style: Arial, palette C (up #C8553D, down #3B6FB6, linked #D98C1F, all pairs grey), slide and paper versions, no explanatory text on panels. Descriptive only; no rule is adopted here.
