# m74 binding strength vs Perturb-seq response, correlation (Figure 5)

Asked by Yuyang, 2026-12-11: "we could do a correlation instead". Instead of yes / no calls (responder, up / down), correlate the continuous strength of our binding at each gene with the continuous, signed Perturb-seq response, per TF and by ChromHMM element class. Written and committed before any numbers. Nothing is fitted; split_v1 labels kept as columns only. No RNA-seq features. (Named m74 because regulatome/m73_hub_perturbseq already exists.)

## Inputs
- Response: Perturb-seq z (z_top25, top 25 % sgRNA cells; m48 tables via m64 features.npz `Z`, `OK`), 63 TFs with knockdown x 11,228 genes; own-target genes excluded as before.
- Stage 1 links (183,470; 56 TFs with links) and per-gene binding features from m64 features.npz (`abc_sum`, `signal_max`) and m72 out/m72_features.npz (linked peaks per class, ABC share per class; class = summit rule of m72: P promoter within +-1 kb of a RefSeq Select TSS, else ChromHMM state at the summit, E enhancer, R repressive, O other).
- Depth: fragments and cells per TF from regulatome/m21_tf_tiers/out/tf_evidence_table.tsv.

## Scores per TF-gene (x)
1. ABC sum: summed ABC score of the TF's linked bound elements at the gene.
2. Peak signal: signalValue of the strongest linked peak.
3. Linked peaks: number of linked peaks (sum over the four classes).
4. ABC sum by class: ABC sum x ABC share of class P, E, R, O (element class = class of its strongest bound peak; links made only by the 10 kb window have no ABC score).
5. Signed score = ABC sum at P + E minus ABC sum at R.

## Response (y)
(a) signed z; (b) |z|.

## Gene sets
(i) linked genes: score above 0 (scores 1-4); for score 5, genes with any Stage 1 link. (ii) all OK genes of the TF, unlinked genes at score 0.
A TF x score x set cell is kept only with >= 20 genes; n reported everywhere.

## Statistics
- Per cell: Spearman rho, bootstrap 95 % interval over genes (200 resamples, seed 20261211), n genes.
- Swap reference: TF A's scores against TF B's z, B drawn uniformly from the other 62 TFs (200 draws per TF, seed 20261211; genes OK in B within the same gene set; the class scores use the same draw, i.e. within class). Swap mean and 2.5-97.5 % range; two-sided empirical p per TF = (1 + #draws with |swap - swap mean| >= |real - swap mean|) / 201; for the median across TFs the same with the per-draw median across TFs.
- Depth: fragments, cells and number of links listed next to each rho; Spearman correlation across TFs between rho and number of links (and fragments).
- Pooled: median rho across TFs, sign test (binomial on rho > 0) and Wilcoxon signed-rank p, for all TFs with the cell, and for the broad TFs (m45 list RBBP4, XPA, RBBP7, NFYA, E2F3, ZNF507, DDIT3, SOX4, NME2, ZNF703; 8 have a knockdown) as their own group. One pooled correlation over all TF-gene pairs after ranking x and y within TF (Pearson of within-TF percentile ranks).

## Expectation (declared now)
If binding strength drives response, rho with |z| is positive and above the swap. If P / E binding activates, rho with signed z is negative for the P and E scores (knockdown lowers the gene) and positive for the R score. The swap tells whether any of it is specific to the TF; inside the swap range = not TF-specific.

## Outputs
Longleaf regulatome/m74_binding_response_correlation/out/binding_response_correlation.xlsx (sheets per_TF, per_TF_by_class, pooled, swap, binned, notes); Mac perturbseq_matrix/stage2_ml/binding_response_correlation.xlsx; Figure5/stage2_correlation/: (1) per-TF rho dot plot, TFs ordered by rho, swap range grey band, signed z and |z| panels (ABC sum; linked genes and all genes); (2) rho with signed z by class P, E, R, O and signed score, dots per TF with the median; (3) binned scatter for the TF with the largest |real - swap mean| among scores 1-3 on linked genes: 20 quantile bins of the score, mean z per bin with 95 % interval. Slide and paper sizes, Arial, palette C (ours #D98C1F, swap #9A9A9A, up #C8553D, down #3B6FB6), no explanatory text on panels.
Script m74_corr.py, run.sbatch.
