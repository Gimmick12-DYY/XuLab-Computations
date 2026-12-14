# m77: a model that predicts each TF's own regulation (spec, 2026-12-14, written before any number)

User (2026-12-14, project chat, on the m76 matrix): "No this is just essentially not evident, standardization won't help, we need to find a way to let the model actually predicting the real regulations.."
Aim: a TF's prediction should match that TF's own knockdown better than other knockdowns, judged on the plain matrix (diagonal vs off-diagonal, no centring). No RNA-seq feature. No K562 data.

## Fixed inputs (nothing recomputed)
- Response: m23 z (top-25 % cells; 63 knockdowns x 11,228 genes; OK mask, own gene removed). Split halves: m75 out/response_halves.npz (cells and controls both split, 20 splits).
- Stage 1 links: m64 features.npz (183,470 links, 56 TFs with links). Split split_v1 (43 development, 20 test TFs), m64 TF folds (sha256 checked), chromosome folds, LightGBM settings and seed 20261207.
- Reads near the TSS: m75 out/binding_counts.npz. ChromHMM and ATAC at our peaks: m72 out/m72_features.npz.
- Motifs: HOCOMOCO v11, one motif per TF as m9 / m10 (31 TFs; those with a knockdown are used). Promoter scan = m9 work/fimo (best FIMO log-odds within TSS +- 500 bp, sites at p < 1e-3; genes without a site get a value below the lowest score, tied).

## Diagonal statistics (same for every matrix)
Rows = predictor TF, columns = actual knockdown. Cell = Spearman correlation over the genes tested in both. Per TF: own value, mean of the other columns, rank of the own cell in its row (of all knockdown columns) and in its column (of all predictor rows). Per group of TFs (square block of the shared TFs): mean own, mean others, gap = own - others, number ranked first and in the top 5, permutation of the column labels (10,000, seed 20261214): one-sided p (own larger), two-sided p, 2.5-97.5 % interval of the permuted gap.
Chance: rank 1 = 1 of 63 columns, top 5 = 5 of 63 (8 %).

## Part A. Can this Perturb-seq show a diagonal?
A1 actual vs actual: half 1 of knockdown i vs half 2 of knockdown j, signed z, all tested genes, mean of 20 splits, 63 x 63. The A1 set = TFs whose own other half ranks in the top 5 of the row; the rank 1 subset is listed separately. The set is fixed from the response only.
  Side line (table only): the same with the TF-specific response (below) computed inside each half.
A2 reference predictors without our data: (a) own motif at the promoter (score above); (b) bulk ChIP within 10 kb of the TSS: sum of the signalValue of the peaks with the summit within 10 kb. ChIP-Atlas peak files (data/benchmark_alternatives, uniform MACS2 q < 1e-5); HEK293T files when the TF has a non-empty one, otherwise HEK293; a TF's score = mean within-file gene rank over its files; ZNF282 has no ChIP-Atlas file, so the held HEK293T ChIP-exo peak file is used. Cell line labelled per TF.
  These scores have no direction: a knockdown of an activator lowers its targets (negative correlation with signed z), of a repressor raises them. So each is given against signed z (two-sided p; rank from the top and from the bottom) and against absolute z (one-sided p, own larger).
A3 m76 P1 and P3 (linked genes) with the same statistics for the A1 set, next to A2 on the TFs shared with each A2 predictor.

## Part B. Training on the TF's own regulation
Target (TF-specific response): s = (z - median of the gene's z over the other 62 knockdowns) / (1.4826 x MAD over the other 62). Own gene excluded (OK).
  The gene medians use all knockdowns, test TFs included. Genes are held out by chromosome fold in every fit, so a scored gene's values never enter training.
Labels: (1) regression on s, clipped to +-10; (2) classifier: specific responder = |s| >= 3 AND, in more than half of the 20 splits, both halves have the sign of s (half value = half z minus the gene's median over the other 62 knockdowns in the same half); (3) direction among specific responders (up = 1), used only to give the classifier a sign. Responder pairs reported per TF.
Predictions: REG = regression; CLS = P(specific responder); CLSdir = CLS x (2 P(up) - 1).
Rungs (the same rows for all):
  R0 control, motif at the promoter only, no binding value: best promoter score, p < 1e-4 site yes / no.
  R1 our binding only: ABC sum, strongest peak signal, number of linked peaks (m64); reads within 1 / 10 / 50 kb of the TSS as log counts and as log reads per million; ATAC at the bound elements (m72, 7 columns); ChromHMM class shares of the linked peaks (number per class / total, 4 columns, and ABC share per class, 4 columns).
  R2 = R1 + own motif under OUR linked peaks (FIMO p < 1e-4 in the called peak interval, at least summit +- 100 bp): number of linked peaks with a hit, best score, share of linked peaks with a hit. STAGE 3 TYPE INPUT (motif); the user may drop it.
  TFs without a HOCOMOCO v11 motif have missing motif values. R0 is trained and scored on motif TFs only.
Frames: main = Stage 1 links (as m76); second = all tested pairs (R1 and R2 features 0 for unlinked pairs except the read counts).
Fits: LightGBM, frozen m64 settings (as m76_fit.py). Development TFs: 5 TF folds x 5 chromosome folds, TF left out. Test TFs: trained on all development TFs, genes by chromosome fold, scored once per rung, label and frame. No tuning and no change after seeing any number.
Evaluation: predicted x actual matrix against the plain signed z (main) and against s; CLS against |z| and |s|. Genes: the row TF's linked genes for the links frame; all genes for the all-pairs frame. Groups: all, development, test, A1 set, motif TFs, motif TFs in the A1 set.
Precision and recall: specific responders among the top 10 % of each TF's linked genes by CLS; base rate; swapped-TF value = the same gene lists scored on the other knockdowns' specific responders.

## Readings declared now
- Primary cell: REG, links frame, plain signed z, all TFs. "Predicts the TF's own regulation" = one-sided p < 0.01 on all TFs AND one-sided p < 0.05 on the test TFs alone. p < 0.05 on one of them only = "weak". Otherwise "no".
- Best rung = the largest own - others gap on the DEVELOPMENT TFs; its test value is then read once. 3 rungs x 2 predictions are compared, so a single small p on one of them is not a success by itself.
- If the A1 set is small, the benchmark limits what any model can show; say so with the number.
- If R2 beats R1 only on motif TFs, the gain is from the motif, not from our binding; if R0 does as well as R2, binding adds nothing to the motif.

## Outputs
Longleaf out/; Mac perturbseq_matrix/stage2_ml/tf_specific_model.xlsx and Figure5/stage2_tf_specific/ (heatmaps: actual vs actual, motif, bulk ChIP, best Part B rung; bar chart of own - others for every predictor with permutation intervals; slide and paper; Arial; down #3B6FB6, up #C8553D).
