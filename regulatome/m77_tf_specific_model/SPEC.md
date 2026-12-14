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

# Amendment 1 (2026-12-14, written before any number of part A or B was seen): gain from profiling many TFs together

User (2026-12-14, project chat): "Remember, the overall big picture for the analysis here is trying to show the gains from profiling multiple TFs at the same time, and that's what we want to show, not something suggesting that which model is better or what".
The one question: how much better is a TF's knockdown response predicted from the binding of ALL the TFs profiled together than from that TF's binding alone? Part B above (R0 / R1 / R2, motif features) is dropped. Part A was already submitted (job 13214862): A1 is reported, A2 and A3 stay in the workbook only, no figures.

## Rows, folds, models
One row per knockdown TF and tested gene (all 707,239 OK pairs), so every rung ranks all pairs. LightGBM with the frozen m64 settings and seed. Development TFs: 5 TF folds x 5 chromosome folds; test TFs: trained on all development TFs, 5 chromosome folds. Neither the scored TF's response nor any response of the scored gene is in the training data. No tuning. Development predictions are written before the test TFs are scored; each rung and label is scored once.
Other TFs enter only through their binding. No knockdown label of another TF is a feature. No RNA-seq, no motif, no K562.

## Rungs
- S1 single TF: ABC sum, strongest peak signal, number of linked peaks (m64); reads within 1 / 10 / 50 kb of the TSS, as log count and log counts per million (m75); ATAC at its bound elements (m72, 7 columns); ChromHMM class shares of its linked peaks (by number and by ABC, 8 columns).
- C1 accessibility control = S1 + gene-level HEK293T OmniATAC: reads within 1 / 10 / 50 kb, IDR peaks within 10 kb, ChromHMM state at the TSS (18 states). No other TF.
- S2 whole panel = S1 + for each of the 79 panel TFs the reads within 10 kb (log2 CPM + 1) and linked yes / no (q <= 0.05 peaks, Stage 1 rule), + number of OTHER panel TFs linked and the summed reads of the OTHER panel TFs. The row TF's own panel columns keep their values (the same information is already in S1); blanking them would tell the model which TF the row is.
- S3 panel + relations = S2 + partners: number of frozen v2 candidate partners (1,198 pairs) linked to the gene, and any yes / no; + Figure 3 coordinated-binding links (m38 rule E, frozen Cicero edges > 25 kb): own TF yes / no, number of panel TFs.
- S2k gain curve: S1 + a random set of k panel TFs (their columns and the two summaries over the set), k = 1, 3, 10, 30, 10 draws each (seed 20261214 + 1000 k + draw); the full panel (S2) is the end of the curve. If the row's own TF is drawn it adds nothing for that row.
- Two controls added here, because S2 against S1 alone cannot say where a gain comes from: C2 pooled panel = S1 + only the two summaries (how many other TFs are linked, summed reads), i.e. the panel without TF identities; S2A = S2 + the C1 columns, i.e. what the panel adds when an ATAC experiment is already there.

## Labels
Main: responder |z| >= 2 (63,954 pairs). Direction (up = 1) among responders. Regression of signed z. Secondary: regression of the TF-specific response s (above, clipped to +-10). The gain curve uses the responder label only.

## Readouts (development and test TFs separately)
1. All-pairs precision-recall: pooled ranking, and per-TF cut (top k genes of each TF, counts pooled); precision at recall 0.5, 1, 2, 5, 10, 20, 30, 50, 70, 90 %; precision and recall at the Stage 1 list size; base rate; Stage 1 point. Ties: expected hits.
2. Top 10 % and 25 % of each TF's Stage 1 linked genes.
3. Per TF: average precision (responder) and Spearman of predicted vs actual signed z (regression), S1 and S2, gain with a 95 % interval from 1,000 gene resamples (Spearman intervals on the full-sample ranks); number of TFs whose interval is above 0 / below 0. Groups: 8 broad TFs, 7 TFs without linked genes, the other 48. (The 7 still have their own reads near the TSS in S1.)
4. Gain curve: average precision (pooled and mean per TF) and precision at 10 % recall against k, mean and range of the draws.
5. LightGBM gain importance of S2 (test models, mean of 5) summed per panel TF, top 15.
6. Predicted x actual matrix (regression on signed z, all genes) for S1 and S2: own, others, ranks, permutation p.
7. Direction: share called correctly and AUROC among responders.

## Readings declared now
Test statistic: mean over TFs of the per-TF average precision difference, 95 % interval from 10,000 TF resamples, test TFs (development beside it).
- "The panel helps" = S2 - S1 interval above 0 on the test TFs.
- "More than one ATAC experiment would give" = S2 - C1 interval above 0 AND S2A - C1 interval above 0.
- "Which TFs are in the panel matters, not only how many reads" = S2 - C2 interval above 0.
- "The panel predicts the TF's own response" is a separate claim and needs readout 6 (one-sided p < 0.05 on the test TFs): a gain in readouts 1-3 can come from genes that respond to many knockdowns.
- All four are reported whichever way they come out.

Outputs: out/panel_gain.xlsx; Mac perturbseq_matrix/stage2_ml/panel_gain.xlsx and Figure5/stage2_panel_gain/ (PR curves, gain curve, per-TF gain, the two matrices; slide and paper; Arial; S1 #9A9A9A, C1 #7FA6DB, S2 #D98C1F, S3 #C8553D).

## Amendment 2 (2026-12-14, before any number of this run): the all-cell benchmark
Decision in the project chat (2026-12-14 20:07Z): the benchmark is the all-cell z (m82). All rungs, labels and the gain curve are fitted and read again with that z; this is the main version, the top 25 % run is a side result. Unchanged: code, inputs, the 63 TFs with their folds and development / test split, settings, seeds, readouts and the declared readings. The 14 TFs that only the all-cell benchmark adds are not in this run, because their Stage 2 inputs and folds do not exist yet. Output: out/all_cells/. m77 part A (split halves of the top 25 %) is not repeated here; the all-cell split halves are in m78.
