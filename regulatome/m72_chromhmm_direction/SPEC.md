# m72: ChromHMM class of our linked elements and the direction of regulation; Stage 2 without RNA-seq (spec, 2026-12-11, written before any number)

User (2026-12-11, project chat): "No for Figure 5 I think we were wrong, we shouldn't be putting RNA-seq, that's cheating overall"; "nope we use HEK293T ATAC, and also for H3K37ac [H3K27ac], maybe we could simply just use chromHMM element annotations to tell else if the binding data we have that are correponding to the enhancers or repressors and eventually help determine the direction of regulation of the TFs".
Consequences fixed here: no RNA-seq anywhere (no gene expression, TF expression or NTC pseudo-bulk feature); no gene length, CpG-island or TSS-density feature; every feature is anchored on OUR binding (a TF-gene pair without a Stage 1 link has all features 0, as in the m64 all-pairs frame). Control expression is used only to match random genes in the references of part B, never as a model feature.

## Fixed inputs (nothing recomputed)
- Stage 1 links: as m64 (lab MACS2 q <= 0.05 peaks, summit in own promoter element or a canonical Hi-C ABC element linked to the gene (m2c, ABC >= 0.02), or summit within 10 kb of the TSS); 183,470 links, 63 TFs x 11,228 genes. Peak-gene pairs rebuilt with the m64_features.py routes; asserted to give the same 183,470 links.
- Label: |z| >= 2 (m23 z, own gene removed; 63,954 targets); second row |z| >= 3 (11,237). Up = z > 0, down = z < 0.
- Split: split_v1 (43 development, 20 test TFs), m64 TF folds (tf_folds.tsv, sha256 checked) and chromosome folds (m18), LightGBM settings and seed 20261207 of m64, unchanged.
- Broad TFs: the m45 grouping {RBBP4, XPA, RBBP7, NFYA, E2F3, ZNF507, DDIT3, SOX4, NME2, ZNF703}; those with a knockdown are reported as their own group beside all TFs and the rest.

## A. Class of each linked peak
- ChromHMM: HEK293T 18-state ChromHMM (ENCODE ENCFF071AXS, hg38; XuLab/data/HEK293T_chromHMM18.bed.gz, the file used in Figure 3).
- Class of a peak (Figure 3 classes, at the summit): P promoter = a RefSeq Select TSS within +-1 kb of the summit (the Figure 3 TSS set); otherwise the state at the summit: E enhancer (EnhA1, EnhA2, EnhG1, EnhG2, EnhWk, EnhBiv), R repressive (ReprPC, ReprPCWk, Het, ZNF/Rpts), O other (TssA, TssFlnk, TssFlnkU, TssFlnkD, TssBiv outside +-1 kb of a TSS, Tx, TxWk, Quies, no state). Figure 3 used any state within the peak +-1 kb (enhancer first); the summit rule is used here as asked, and the +-1 kb rule is reported beside it as a count table only.
- Per TF-gene link: class of the strongest linked peak (max signalValue; ties: P > E > R > O); number of linked peaks per class; share of the summed ABC score of the bound ABC elements per class (element class = class of its strongest bound peak; links made only by the 10 kb window have no ABC share); any-R flag.
- Table: links per class per TF (strongest-peak class and any-R), all TFs listed even with 0.

## B. Direction, descriptive
- Responders = OK pairs with |z| >= cutoff. Up share = up / (up + down). For each TF, and pooled over TFs (all 63; broad; non-broad; dev 43; test 20): linked responders split by class of the strongest linked peak (P, E, R, O; main) and by any-R link yes / no (second); counts up and down in every cell.
- Reference 1: the same TF's unlinked responders (each knockdown has its own up / down balance).
- Reference 2: expression-matched random genes: for each TF and class, as many unlinked genes as the class has linked genes, drawn within control-expression deciles (m48 NTC pseudo-bulk, OK genes of that TF), 1,000 draws (seed 20261211); up share among the responders of each draw; median and 2.5-97.5 % reported, pooled = sum of up / sum of responders per draw.
- Reference 3: swap within class: for each class, the TF x gene incidence of links with that strongest-peak class is curveball-swapped between TFs (TF list sizes and gene link counts within the class kept; m69 design), 200 samples (burn 10,000 trades, thin 200, seed 20261211); pooled up share of the responders among swapped links.
- Tests: within TF, up share of R-class links vs E-class links and vs P-class links: (i) paired across TFs with >= 5 responders in both classes, Wilcoxon signed-rank on the per-TF difference; (ii) pooled Mantel-Haenszel odds ratio (up vs down x R vs E, strata = TFs) with 95 % CI; (iii) the same pooled R-minus-E up-share difference and MH OR on the swap samples (classes swapped separately), one-sided empirical p. Same for any-R yes vs no.
- Reading declared now: R links pointing to de-repression would show a higher up share (gene goes up when a repressor is knocked down) than E and P links, beyond reference 1 and beyond the swap reference. If the R-minus-E difference is inside the swap range, the class does not carry direction information.

## C. Stage 2 without RNA-seq
- Features (all from our linked peaks; 0 for unlinked pairs):
  ABC = the 14 m64 ABC features.
  CHMM = strongest-peak class (one-hot P / E / R / O), linked peaks per class (4), ABC share per class (4), any-R flag.
  ATAC = HEK293T OmniATAC at our binding: max and sum ATAC RPM of the bound linked ABC elements (m2c EnhancerList ATAC.omniatac_merged RPM), number and fraction of linked summits inside an OmniATAC IDR optimal peak (data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz), max signalValue of those ATAC peaks.
  K27 = max and sum H3K27ac RPM of the bound linked ABC elements (m2c EnhancerList H3K27ac.RPM).
- Rungs: (1) ABC; (2) ABC + CHMM; (3) ABC + ATAC + CHMM; (4) ABC + ATAC + CHMM + K27 (variant).
- Label 1, responder |z| >= 2 (and |z| >= 3): main frame Stage 1 links only, keep top 75 / 50 / 25 / 10 % of each TF's links by score, pooled precision and recall (recall over all targets of the TF set); all-pairs frame (all OK pairs of the TF set, models trained on all pairs of dev TFs) with the m64 Amendment 3 curve A (pooled ranking, tie groups expected) at the recall levels 0.5-100 % and precision / recall at the Stage 1 list size.
- Label 2, direction among linked responders (up = 1): LightGBM on linked responder pairs only; share called correctly (score >= 0.5) and AUROC; baselines: always the TF's own majority direction (uses that TF's labels; an upper reference, not a model), always the dev-set majority direction, and rung (1).
- Models: m64 LightGBM settings unchanged (lr 0.05, num_leaves 31, min_data_in_leaf 100, feature_fraction 0.8, bagging 0.8 every iteration, up to 2,000 trees, early stopping 50 on inner-validation log loss, then refit), seed 20261207. Dev: 5 TF folds x 5 chromosome folds; test: models trained on all 43 dev TFs on genes outside each chromosome fold, the 20 test TFs scored once per rung and label after the dev table is written. No tuning, no iteration on test.

## Outputs
Longleaf regulatome/m72_chromhmm_direction/out/; Mac perturbseq_matrix/stage2_ml/stage2_chromhmm_direction.xlsx (sheets class_counts, class_counts_pad1kb, direction_pooled, direction_per_TF, direction_tests, rungs_responder, rungs_allpairs_curve, rungs_direction, notes); Figure5/stage2_chromhmm/ (slide and paper; Arial, palette C, up #C8553D, down #3B6FB6). Scripts m72_build.py (A, B and features), m72_fit.py, m72_summary.py, run_*.sbatch.
