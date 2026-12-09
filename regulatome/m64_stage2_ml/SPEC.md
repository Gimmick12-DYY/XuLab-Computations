# m64: Regulome Stage 2, machine learning with external information (spec, 2026-12-07, written before any number)

User (2026-12-07): "Yep we can use |z| >=2 as the cutoff, and let's move to stage 2: Machine learning with external information: RNA-seq for example"; "when I mean external information it means we don't plug in the information from our analysis, leave motif, coordinated binding and cobinding information to stage 3"; "stage 2 should be built on our ABC results, not simple binding of each TF"; "you kept train and test splits for the TFs right?".
This replaces the 2026-11-18 definition of Stage 2 (coordinated binding). Motif, coordinated binding and co-binding are reserved for Stage 3; no motif, coordinated-binding, co-binding, TF-pair, partner or other-TF-at-the-gene feature enters Stage 2.

## Fixed from Stage 1 (closed; nothing recomputed)
- Links (Stage 1 ABC Regulome): lab MACS2 peaks with q <= 0.05 (narrowPeak column 9 >= -log10 0.05), summit in the gene's promoter element or a canonical Hi-C ABC element linked to the gene (m2c build, ABC >= 0.02, self-promoter included), or summit within 10 kb of the TSS. 183,470 links over 63 TFs x 11,228 genes; 7 TFs have no link.
- Label: |z| >= 2 (m23 z, top-25 % sgRNA cells vs GEM-weighted NTC), own gene removed; 63,954 positives. Stage 1 in both 17,820, precision 9.71 %, recall 27.86 %. Up = z >= 2, down = z <= -2.

## Train / test
- Final test TFs = the split_v1 held-out TFs (regulatome/m6_improve/split_v1.tsv, commit 5c094a6) among the 63: 20 TFs (AKAP8L, CHAMP1, FOXC1, HOXB6, HOXC9, MEF2A, MTF2, NFYA, NR1D2, PCGF6, RELA, TBX3, ZBTB43, ZNF282, ZNF507, ZNF512, ZNF512B, ZNF746, ZNF777, ZUFSP). Never used for training, block choice, tuning or early stopping; scored once, with the ladder below fixed now.
- Development = the 43 split_v1 development TFs. Cross-validation: 5 TF folds x 5 chromosome folds. TF folds: dev TFs sorted by number of q <= 0.05 peaks, cut into consecutive blocks of 5, fold labels 0-4 permuted within each block (numpy default_rng seed 20261207); written to tf_folds.tsv by the feature job and committed (with sha256) before any fit. Chromosome folds: m18_ml_v2/folds.tsv (whole chromosomes, sha256 in m18_ml_v2/folds.tsv.sha256). A prediction for (TF fold a, chromosome fold b) comes from a model trained on dev TFs outside a and genes outside b. Early stopping inside the training rows: inner validation = training TFs of fold (a + 1) mod 5; then refit on all training rows with the best number of trees.
- Test: for each chromosome fold b, a model trained on all 43 dev TFs, genes outside b (inner validation for early stopping = dev TF fold 0, then refit), predicts the 20 test TFs on chromosome fold b. Every test prediction comes from a model that saw neither that TF nor that chromosome.
- Beside the main split, labelled: TF split only (genes not held out; 5 TF folds, as m32).

## Feature blocks
ABC  Stage 1 ABC result at the Stage 1 setting only (q <= 0.05 peaks of that TF, the same link table that gives 183,470 links): link yes/no; link type flags (summit in own promoter element; summit in a non-self ABC element; summit within 10 kb of the TSS); number of bound ABC elements linked to the gene; number of peaks within 10 kb of the TSS; ABC score of bound elements (sum, max); distance to the TSS of the nearest bound distal element; distance of the nearest summit within 10 kb; peak strength of the linking peaks (max signalValue, sum signalValue, max -log10 q); max signalValue x ABC score. No binding feature that does not come through this link table.
R    RNA-seq, external bulk HEK293T (main): GEO GSE197081 (wild-type HEK293T rep1-2, gene_readcount) and GSE135505 (wild-type HEK293T rep1-2, readcounts_unfiltered); TPM from counts and gene length (GSE197081 lengths from its gene_fpkm table, GSE135505 its width column), log2(TPM + 1), mean over the 4 samples; gene by Ensembl ID (GSE197081) or symbol (GSE135505), averaged where both exist. Features: expression of the gene; expression of the TF (TF gene; HP1 = mean of CBX1/3/5, ZUFSP = ZUP1). Files in XuLab/data/rnaseq_hek293t/. GSE152177 (8 edited HEK293T clones, FPKM) is used only to report agreement (Spearman) between sources. Side check, labelled "NTC pseudo-bulk": the same two features from the mean log1p CP10k of the 218,838 non-targeting cells (m48 ex), which shares cells with the label.
X    Other external data, gene level: m18 block A as built (promoter ATAC and H3K27ac, CpG-island promoter, number of ABC links, summed ABC, distal ABC sum, distal H3K27ac sum and ABC-weighted, ChromHMM state at the TSS, Hi-C loop anchor; m18_ml_v2/features/gene_A.npz), gene length (ABC GeneList end - start), distance from the TSS to the nearest other universe TSS.

## Models
LightGBM binary classifier (lr 0.05, num_leaves 31, min_data_in_leaf 100, feature_fraction 0.8, bagging_fraction 0.8 every iteration, up to 2,000 trees, early stopping 50 on inner-validation log loss; no grid). Reference: elastic-net logistic regression (saga, l1_ratio 0.5, C 0.1, standardised log1p features, scaler fitted on training rows). Seed 20261207.

## Frames and ladder (fixed)
Main frame, "Stage 2 refines the Stage 1 ABC Regulome": examples = Stage 1 links only. Rungs: ABC; ABC + R; ABC + R + X; R + X (no ABC); side check ABC + R(NTC pseudo-bulk) + X. Unfitted references on the same links: Stage 1 order by strongest linking peak signalValue; Stage 1 list as is.
Secondary frame, labelled: all TF x gene pairs (non-links: link = no, ABC features 0). Rungs: ABC; ABC + R + X; R + X. Reference: the Stage 1 list.
Reading: "ABC adds" = ABC + R + X above R + X; "external data add" = ABC + R + X above ABC.

## Metrics (plain precision and recall with list sizes; no shuffle, no over-chance column)
Main frame: keep the top 75 / 50 / 25 / 10 % of each TF's links by model score (round up); pooled over TFs: kept, in both, precision = in both / kept, recall = in both / all |z| >= 2 targets of the TF set (TFs without links included); per-TF median precision and recall; up and down separately; also the top X % ranked across TFs (pooled). Stage 1 row on the same TFs beside each.
Secondary frame: top N pairs with N = Stage 1 links of the TF set, N = |z| >= 2 targets of the TF set, and top 2,196 genes per TF; same columns.
Full precision-recall curves (main frame) per rung, dev CV and test, with the Stage 1 point marked.
Dev numbers are cross-validated; test numbers are one-time; each with its Stage 1 reference on the same TFs. Both splits for dev.

## Outputs
~/Desktop/HEK293T-ATGTAG/perturbseq_matrix/stage2_ml/stage2_ml_precision_recall.xlsx (sheets summary, per_TF, ladder, notes); ~/Desktop/HEK293T-ATGTAG/Figure5/stage2_ml/stage2_precision_recall_curve_{slide,paper} (palette C, Arial, slide labels >= 12 pt). Scripts m64_features.py, m64_fit.py, m64_summary.py, run_*.sbatch.

## Amendment 1 (2026-12-07, before any fit; user: "let's instead use 50% up-regulation and 50% down-regulation" and "No we want this, I think that is very reasonable, the original one is not good")
Main label = fold change 50 %, definition (i): up >= 1.5x or down <= 0.5x; fold change = log2((KD mean CP10k + 0.1)/(GEM-weighted NTC mean CP10k + 0.1)) averaged over the TF's units (m50), stored as LFC in features.npz. Beside it, same features, split, rungs, models and metrics, each its own fit array and summary: (ii) symmetric, up >= 1.5x or down <= 1/1.5x; and |z| >= 2 (secondary). Outputs carry the suffix _fc50i / _fc50ii (none for |z| >= 2). Up / down = sign of the fold change (of z for |z| >= 2). Tables add two reference lines per set: share of all TF-gene pairs that are targets, share of all pairs that are linked.

## Amendment 2 (2026-12-09, before any fit on this label; user choice on the decision card: "Centred, 1.25x up or down")
Main label becomes fc125_centred: target if the TF-centred fold change (FC divided by the TF's median FC over its OK genes) is >= 1.25 or <= 1/1.25; up / down by the same rule. Expected 98,222 targets (m68 check). Same features, rungs, TF x chromosome folds, split_v1 dev / test; the test TFs are scored once for this label. Outputs with suffix _fc125_centred; earlier labels' outputs are kept.
