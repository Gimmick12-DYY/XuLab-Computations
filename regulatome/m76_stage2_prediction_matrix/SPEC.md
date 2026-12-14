# m76 Stage 2 predicted vs actual knockdown response, TF by TF correlation matrix (Figure 5)

Asked by Yuyang, 2026-12-14: "No, what I meant is the stage 2 result: targeted gene with its direction right? (or projected knockdown responses basically) and the actual (perturb-seq responses)". Rows = the Stage 2 predicted knockdown response of each TF, columns = the actual Perturb-seq response of each TF, diagonal = a TF's prediction against its own knockdown. Written and committed before any numbers. Already known: the m72 responder precision and direction accuracy (test direction 58.3 % correct vs 58.1 % for the unlinked-responder majority).

## Predictions (no RNA-seq features)
Features = m72 main rung, ABC + ATAC + ChromHMM at our linked peaks. Frozen m64 LightGBM settings, seed, TF folds and chromosome folds (split_v1). A TF is always scored by models that did not train on it, nor on the genes scored: 43 dev TFs out of fold (5 TF x 5 chromosome folds), 20 test TFs from models trained on all dev TFs. No tuning.
- P(responder at |z| >= 2): saved m72 predictions (pred_links_z2_ABC_ATAC_CHMM).
- P(up): the m72 direction model. Its saved scores cover only linked responders, so the same models are refitted (same rows, settings, seed) and applied to every linked gene; check: they must reproduce the saved scores on the responders.
- P1 = P(responder) x (2 P(up) - 1), linked genes; unlinked = 0.
- P2 = +1 / -1 (P(up) >= 0.5 or not) for the top 10 % of the TF's links by P(responder) (count rounded up, as m72), 0 otherwise; also top 25 %.
- P3 = regression of signed z (LightGBM, squared error, otherwise the same settings and folds, early stopping on squared error), linked genes; unlinked = 0.

## Actual response
Signed z_top25 of the 63 knockdowns (m64 features.npz Z, OK). For P2: +1 / -1 / 0 at |z| >= 2.

## Matrices
56 TFs with links (rows) x 63 knockdowns (columns). Spearman for P1 and P3, Pearson of the two ternary vectors for P2. Gene sets: the row TF's linked genes (main); all tested genes. The own genes of both TFs are dropped in each cell. Double-centred = cell - row mean - column mean + grand mean, over the 56 x 63 matrix. RELA has only 19 linked genes, so its row is mostly noise; it is kept and the statistics are also given without it. A row with an undefined correlation (constant vector) is left out of the statistics and listed.

## Diagonal statistics (per matrix, raw and double-centred)
- Mean diagonal; mean off-diagonal (the same rows, the other shared TFs' columns).
- Rank of the own knockdown in its prediction row (of 63) and of the own prediction in its knockdown column (of 56), rank 1 = largest; number first and in the top 5.
- Permutation of the column labels among the shared TFs, 10,000 (seed 20261214): one-sided p (mean diagonal at least as large; the expected direction) and two-sided p. Raw and double-centred give the same p, because centring adds the same constant to every permuted mean.
- Groups, each with labels exchanged within the group: all; without NRF1; without RELA; dev; test; broad 8; the other 48.
- Added control: labels exchanged only within the same held-out set (dev TF fold 0-4, or test). The model of a dev TF was trained on the other folds' knockdowns, so an off-diagonal column may be a training TF while the diagonal never is; within a held-out set every column is equally unseen.

## Reading, declared now
If Stage 2 predicts TF-specific responses, the own knockdown is the best match: diagonal above off-diagonal, p < 0.05, own cell first far more often than 1 of 56. If the diagonal equals the off-diagonal, the prediction describes genes that respond to any knockdown.

## Outputs
out/stage2_prediction_matrix.xlsx (one sheet per matrix, raw then double-centred block; diagonal_stats, per_TF_ranks, notes); Mac perturbseq_matrix/stage2_ml/; Figure5/stage2_prediction_matrix/: heatmaps for P1, P3, P2 on linked genes, raw and double-centred side by side, the same TF order on both axes (average linkage on 1 - Pearson r of the actual z profiles), the 7 knockdown-only TFs at the right, blue-white-red centred at 0 (#3B6FB6, #C8553D), diagonal outlined. Scripts m76_fit.py, m76_matrix.py, m76_plots.py, run_*.sbatch.
