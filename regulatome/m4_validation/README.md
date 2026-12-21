# m4 validation: pre-specified design
Ruling dated 2026-11-02 19:46, before any KD response was computed. Perturb-seq is validation only and never feeds building, selection or weighting.

Two pre-specified arms for every testable TF:
- Arm 1, high-knockdown: each GEM's Non-Targeting Q3 of summed sgRNA UMI as the cut, applied to targeted and NTC cells alike; TFs with >= 50 cells after the cut.
- Arm 2, all-cell: no UMI cut; TFs with >= 50 cells before any cut. Double-centred the same way.

B3 will score both arms for every tier (direct, inferred-physical, inferred-module, cis-coordinated, cis-coordinated-loop) against the same nulls.
The headline figure reports Arm 1 for the TFs it covers and Arm 2 for coverage, side by side; the supplement shows the arms' agreement on the TFs in both. If Arm 1 has fewer than about 20 TFs, Arm 2 leads the figure.
No TF-specific choices. B3 and B4 stay on hold until manifest v3 is written and the counts are confirmed (changed from v2 on 2026-11-02; see the v3 section below).

## B3/B4 pre-specification (design ruling 2026-11-02 20:06, written before any network comparison)
1. Gene universe: genes detected in >= 10% of NTC cells (per arm), fixed now.
2. Primary test, pooled across TFs: for each tier (direct-specific, direct-accessibility-limited, inferred-physical, inferred-module, cis-coordinated, cis-coordinated-loop) and each null (ATAC-only, binding-only, same size per TF), the target-set score per TF = mean |double-centred z| over the TF's predicted targets under its own KD, minus the mean over 1,000 expression-matched random gene sets of the same size (matched on NTC mean); standardise to a per-TF effect. Report the across-TF mean effect with bootstrap CI over TFs and a sign test, per tier and per null, Arm 1 leading, Arm 2 beside it.
3. Diagonal, pooled: matrix M[i,j] = target-set score of TF i's targets under KD j; test diagonal > off-diagonal as a paired difference across the 30 TFs (Wilcoxon, permutation of j within i). No per-TF AUROC as a headline.
4. Reliability ceiling: per TF, Spearman-Brown full-set reliability 2r/(1+r) from the split halves; per-TF effects are shown as descriptive dots with that ceiling, never as pass/fail. Report the pooled effect also after weighting TFs by ceiling, as a sensitivity.
5. V3 (TF-TF similarity vs R1 class) and V4 (hubs) stay as planned, with the same pooled logic: class-wise mean KD-signature correlation vs no-edge pairs, permutation over pair labels.
6. Direct vs inferred: the inferred-tier claim is tested as "inferred targets of recipient TFs score above their ATAC-only null", pooled over recipient TFs, separately for physical, module and cis-coordinated classes.
Unlock B3 only after manifest v3 is written and its counts are confirmed.

## B3 implementation rulings (design ruling 2026-11-02 20:07)
- Double-centring: re-centre within the 10% gene universe.
- Diagonal test: Arm 2 runs the same test over its 77 TFs, with constructs averaged per TF.
- Ceiling-weighted sensitivity: HOXB8, HOXD10 and SOX4 are left out of this sensitivity only (one construct each in Arm 1, so no replicate pair). In Arm 2, constructs are averaged per TF for the pooled tests and shown separately.
- Direct tiers: direct-specific and direct-accessibility-limited replace the single direct tier. Direct-undetermined, if included, is a descriptive row, not a claim.
- Weighting: ceilings range about 6-fold across the middle half of TFs (quartiles ~0.02, 0.07, 0.12), so the weighted sensitivity up-weights the more reliable responders; it remains a sensitivity, not the primary test.
- TFs with replicate r <= 0 (3 in Arm 1) get weight 0 in the weighted sensitivity only, and stay in the primary pooled test.
- Direct-undetermined becomes a descriptive row only if its gene lists check out in the frozen tables; otherwise it is omitted.
- B2 correction: kd_response/out_v2 (job 7901787, kd_response_v2.py) repeats B2 and adds each arm's NTC detection rate and mean per gene; no network contact. B3 reads out_v2.

## Manifest v3 and the cis-coordinated tiers (design ruling 2026-11-02, before any network comparison)
Unlock condition changed from manifest v2 to manifest v3 (r1_tftf/v2_final_v3/frozen_manifest_v3.sha256): v2 was not confirmed because the stratified percentiles admitted negative-z pairs, so v3 adds Cicero excess z > 0 and >= 1 shared edge to the qualification.
- cis-coordinated: descriptive row labelled "n = 1 (ZNF703)", no CI and no sign test.
- cis-coordinated-loop: reported as "no pairs", no test.
- Item 6 for the cis-coordinated class: descriptive only.
The cis-coordinated classes were pre-specified and run; under rules that exclude batch and negative-excess pairs they contain 8 pairs and transfer targets to one TF, so the cis layer is reported as a structural layer (co-localized and coordinated edges) rather than a target-transfer layer at this depth.

## B3/B4 implementation notes (fixed 2026-11-03 before any network comparison was computed)
Script: m4_validation/b3b4.py. Reads manifest v3 and manifest_ablation lists; both are checked before and after the run. Outputs in b3b4/.
- Response: z of the primary units (dual-construct TFs averaged), restricted to genes with NTC detection >= 10% in that arm, then double-centred within that universe.
- Lists: direct = top1000 by rank_k1 per tier in r2_summary; inferred tiers = rows of propagation_table_v3 by edge class, pooled per recipient, all rows (the local-support column of the v1 rows is an annotation; the cis tier already passed the tightened rule). Lists under 10 genes in the universe are not scored.
- Nulls, same size per TF within the universe: ATAC-only = top by S_atac; binding-only = top by S_rawcpm, the TF's raw binding CPM through ABC without accessibility correction (per_tf tables, v1 manifest). The design doc names a binding-only table but none was hashed separately, so this existing column is used.
- Score: mean |r| over the list minus the mean over 1,000 random gene sets drawn within 20 NTC-mean quantile bins, with replacement inside a bin. Effect = score / SD of the random means. Reported per tier: the list, each null, and the paired differences list minus null.
- Panel names: CBX1 and CBX5 both use the HP1 list and are averaged for the pooled tier tests; ZUP1 = ZUFSP. Same-list pairs are left out of the diagonal's off-diagonal mean.
- NEUROD4 (not expressed) is left out of the pooled tier tests and V3 per the expression flag. The diagonal uses all 30 and 77 TFs as ruled, with a sensitivity limited to expressed TFs with significant Phase 1 knockdown. Pooled tiers carry the same sensitivity.
- Diagonal list: each TF's direct top 1,000. Permutation: one random off-diagonal j per i, 10,000 times.
- Reliability: r between half or construct pairs after removing the universe gene means; ceiling 2r/(1+r); weight 0 for r <= 0; TFs without a pair (HOXB8, HOXD10, SOX4 in Arm 1) are left out of the weighted sensitivity only.
- V3: Pearson correlation of double-centred signatures per pair, by frozen v3 class against class "." pairs; 10,000 permutations of pair labels, one-sided.
- V4: hub genes = anchor-hub cores in >= 5 TFs with the TSS within 1 kb and a named gene, with >= 3 of the core's own TFs knocked down in the arm. Moved = |r| in that KD's top decile. Statistic = fraction of those KDs moving the gene, hub against its 10 nearest promoters on rank-scaled ATAC, ABC link count and NTC expression; 10,000 within-set label permutations, two-sided (more responsive or buffered).
- Also reported: the ablation ladder (raw direct, promoter-only, imputed residual, blend) and dual-construct effects separately.
- Anchor hubs may mark HOT promoters, so V4 is read with that caveat.

## B3/B4 run record (2026-11-03)
Job 7942240, code b3b4.py (sha256 57bfcca4454c3eb857433fe3578cc992a42648d34132db666e7d95056d7f8a75), outputs in b3b4/. Manifest v3 and manifest_ablation passed before and after the run.
ZNF703: Arm 1 has 0 cells after the cut, so it is not testable there; Arm 2 has 82 cells, above the 50-cell minimum, so the cis-coordinated row exists in Arm 2 only. cis-coordinated-loop: no pairs.
Not in this pre-specification and not run: edge precision and the library-batch check named in the design doc.
