# R1 v2: cis-coordinated re-freeze (manifest v2)
Status: written; counts awaiting design-thread confirmation. B3/B4 stay locked until then. No knockdown transcriptome data was read for this freeze.
Authorised by the owner's message "go re-freeze here", 2026-11-03 00:30 UTC (cmsg_01A6VP9EADRuxheJwz6jgSRV9eLMLj3S9Q4Uq7uNbnjxk7).
Frozen v1 is unchanged: r1_tftf/v2_final/frozen_manifest.sha256, sha256 735357ffbcac835288bc5cb855ae51386ccf55acfc2d6a6975e34ad393a8593f.
Manifest v2: frozen_manifest_v2.sha256, sha256 199a1eb080564c190d6cd425d97a589661c1eac7d9d0afca5d4d528dfb958cf4. Scope: v1 files, the v1 manifest, the R1 v2 tables here and r2_targets/propagation_ciscoord_v2. The B0 arms are not included; they have m4_validation/manifest_ablation.sha256.
Code: r2_targets/r2_cis_v2.py (sha256 57a4cc5a1ad7e1b7729fb5b22b32cb03a392e16fa86ff9d12d9a5c8395765340), job 7937372. Job 7937241 wrote the same outputs and failed on a print line after them; rerun with the same seeds.

## Order of operations
1. Qualify on Cicero excess percentile >= 0.90 and one other view-1 metric >= 0.90.
2. Loop test (p <= 0.05 and >= 3 looped edges). A pair with no shared edges gets 0 shared, 0 looped, p = 1; listed in cis_candidates_zero_shared.tsv.
3. Batch guard.
4. Per-TF cap of 5 by Cicero excess z, on the surviving pairs.
5. Tightened local support at propagation (recipient Btilde > 0 on >= 2 elements of the set, or >= 1 when the set has one).

## Batch guard
Input: library-group stratum (high-high, high-low, low-low), from the 25-vs-54 split used for the stratified percentiles.
A low-low pair may only carry "cis-coordinated (loop-supported)". A low-low pair that qualifies but is not loop-enriched stays "co-localized", flag batch_guard_fail, w 0, no transfer. High-high and high-low pairs are "cis-coordinated (loop-supported)" if loop-enriched, else "cis-coordinated", w 0.25.
Rationale: 42 of the 64 preview pairs were low-low. A shared library signature can drive both Cicero excess and overlap, whereas Hi-C is external to the libraries.

## Result
64 candidates: 19 added (all cis-coordinated, w 0.25), 0 loop-supported, 38 batch_guard_fail, 7 keep their existing class.
Transfer: 6 new edges, 5 TFs gain (AKAP8L, FOXC1, HOXA5, ZNF703, ZNF768), median 329 genes per TF, local-support survival median 0.32.

## Open issue for the design thread
The percentile is stratified, so >= 0.90 does not imply positive excess: 37 of 58 high-low and 63 of 165 low-low pairs at that cutoff have z <= 0.
11 of the 19 added pairs have z <= 0 and 10 have no shared edges. 5 of the 6 transfer edges come from pairs with z <= 0, 4 of them from pairs with no shared edges. Only ZNF703 <- WIZ_ZNF644_broad_domain (via CHAMP1, z 1.92, 3 shared edges) comes from a pair with positive excess.
The in-recipient-top-1,000 rate is 0.247 for the new edges against 0.325 for matched non-partner recipients.
