# m75 simple binding (raw reads near the gene) vs Perturb-seq response, correlation (Figure 5)

Asked by Yuyang, 2026-12-14: "Can we not use the ABC modeling but instead our simple binding data?", after m74 (ABC / peak scores: every rho tiny and equal to the swapped-TF value) and "why is every correlation tiny?". The m74 correlation is redone with no peaks, no ABC and no link rule. Written and committed before any numbers. Nothing is fitted; no RNA-seq features.

## Inputs
- Binding: per-TF HITAG read files /vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.*.bed.gz (read only). Each row is one read end; its 5-prime end is the row start (+ rows) or end - 1 (- rows, 1 bp long). All rows are used as they are (m74 called this row count "fragments"). Column 4 = cell barcode.
- TSS: GeneList.txt `tss` of the m2c canonical ABC run (the table behind the m74 links and windows).
- Accessibility: HEK293T OmniATAC Tn5 ends, m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz (background = ATAC only; the other TFs are not used as background).
- Response: z_top25, the m74 / benchmark table (m64 features.npz Z, OK): all 63 TFs with a knockdown, including the 7 with no peaks (MSX2, NEUROD4, NR1D2, SETDB1, ZNF503, ZNF581, ZNF79); the TF's own gene is dropped.

## Scores per TF-gene (x)
Number of 5-prime ends within +-1 kb, +-10 kb, +-50 kb of the TSS (count, and CPM = per million rows of that TF; CPM has the same ranks, so the same rho). Genes with no reads score 0. Secondary: the same count adjusted for accessibility = partial Spearman with y given the ATAC 5-prime ends in the same window.

## Response (y): signed z; |z|.
## Gene sets: all tested genes; genes with at least 1 read in the window.

## Correlation statistics (as m74)
Spearman rho per TF, bootstrap 95 % interval over genes (200, seed 20261211 + TF index); swap = the TF's own scores against another TF's z, the same 200 draws as m74 (mean, 2.5-97.5 %, two-sided empirical p). Cells with < 20 genes dropped. Pooled: median rho, TFs above 0, sign and Wilcoxon p, per-draw swap median (mean, range, p); groups: all 63, the 56 TFs with Stage 1 links (same TFs as m74), the 8 broad TFs with a knockdown; Spearman across TFs of rho against reads. The m74 ABC-sum and peak-signal rows (all genes) are put beside them.

## Noise ceiling
1. Response: 20 random splits (seed 20261214). Each split: the TF's top-25 % sgRNA cells into two halves of equal size (+-1), and the NTC cells of every GEM batch into two halves, so the two halves share no cell. z per half by the m23 recipe (GEM-weighted mean log1p CP10k minus NTC, within-GEM NTC variance; TFs with two kept guide-pair units: z per unit, then averaged). Spearman between halves over the tested genes, signed z and |z|, mean over splits; Spearman-Brown 2r / (1 + r). Check first: the same code on all cells must reproduce z_top25. (The half columns already stored by m23 are not used: those halves were very unequal, e.g. ADNP 21 vs 98 cells, and shared the NTC cells.)
2. Binding: 20 random splits of the TF's cell barcodes into two halves, windows recounted, Spearman between halves over all tested genes; Spearman-Brown.
3. Ceiling per TF, window and y = sqrt(binding reliability x response reliability), both Spearman-Brown corrected because the observed rho uses all cells; a negative reliability counts as 0.
4. Added: how much of each reliability is specific to the TF: half 1 of a TF against half 2 of every other TF (mean over TFs and splits), for response and for binding.

## Expectation (declared now)
If simple binding near a gene drives its response, rho with |z| is positive and above the swap, and rho with signed z is negative (knockdown lowers bound genes) and below the swap. The ceiling says how far below 1 any rho must stay. If the observed rho is far below the ceiling, noise alone does not explain the small correlation; if the ceiling itself is near 0, this data cannot show a large rho.

## Binned plot
+-10 kb read count, all genes: zero-read genes are bin 1, the other genes go into 19 equal-size bins (ties broken at random, seed 20261214). Mean signed z and mean |z| per bin with 95 % interval (1.96 SE); grey = mean of the other 62 TFs' z in the same bins. TFs: NRF1, CTCF and the two other TFs with the largest |rho - swap mean| (+-10 kb, unadjusted, all genes, signed z).

## Outputs
out/simple_binding_correlation.xlsx (pooled, per_TF, ceiling, swap, binned, notes); Mac perturbseq_matrix/stage2_ml/simple_binding_correlation.xlsx; Figure5/stage2_correlation_simple/: (1) per-TF rho per window, TFs ordered by rho, swap band grey, ceiling tick; (2) pooled medians, simple windows beside the m74 rows; (3) binned plots. Slide and paper, Arial, ours #D98C1F, swap #9A9A9A.
Scripts m75_response.py, m75_binding.py, m75_corr.py, m75_plots.py, run_*.sbatch.

# Amendment 1 (2026-12-14): TF by TF correlation matrix

Asked by Yuyang, 2026-12-14: "could we get a correlation matrix? for each TF and its Perturb-seq results". Written and committed before any matrix number. The per-TF rho (the diagonal) and the swap means of the main run are already known, so the diagonal is not a new result; the matrix shows it beside every other pair.

- Cell (i, j) = Spearman rho between the binding of TF i (row) and the knockdown response of TF j (column) over all tested genes, without the own genes of i and of j. The diagonal is each TF against its own knockdown.
- Binding: reads within +-10 kb (main), +-1 kb, +-50 kb (63 x 63); m74 ABC sum, unlinked genes = 0 (the 56 TFs with Stage 1 links, rows and columns). Response: signed z; |z|.
- Double-centred: cell - row mean - column mean + grand mean.
- Statistics per version, raw and double-centred: mean diagonal, mean off-diagonal; rank of the own knockdown in each binding row and of the own binding in each knockdown column, rank 1 = largest rho; number of TFs with rank 1 and rank <= 5 (chance: 1 and 5). For signed z the expected sign is negative, so the same counts from the most negative end are also given.
- Permutation: 10,000 permutations of the column labels (seed 20261214), two-sided p for the mean diagonal (around the permutation mean) = (1 + count) / 10,001. On a square matrix the double-centring changes every permuted diagonal mean by the same constant, so raw and double-centred give the same p and the same diagonal minus off-diagonal gap; only the ranks differ.
- Groups: all TFs; without NRF1 (row and column removed before centring); the 8 broad TFs and the other TFs, each as its own square submatrix (centred within it), so that a label is only exchanged with a TF of the same kind. The per-TF ranks are always against all TFs.
- Heatmap order, the same on rows and columns: average linkage on 1 - Pearson r of each TF's double-centred +-10 kb signed row and column profile joined; read depth if no block is visible.
- Workbook sheets added: matrix_10kb_signed, matrix_10kb_abs, matrix_1kb_signed, matrix_50kb_signed, matrix_abc_signed (raw block, then double-centred block), diagonal_stats, own_cell_ranks. Script m75_matrix.py; figures m75_matrix_plots.py.
