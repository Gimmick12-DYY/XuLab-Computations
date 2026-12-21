# R1 v3: cis-coordinated freeze (manifest v3)
Status: written; counts awaiting design-thread confirmation. B3/B4 stay locked until then. No knockdown transcriptome data was read for this freeze.
Authorised by the owner's message "go v3 B3 B4", 2026-11-03 01:39 UTC (cmsg_01A6VP9EADRuxheJwz6jgSRVHTDfWMKS7EEQcQi6CYCicU).
Frozen v1 is unchanged: r1_tftf/v2_final/frozen_manifest.sha256, sha256 735357ffbcac835288bc5cb855ae51386ccf55acfc2d6a6975e34ad393a8593f.
v2 (r1_tftf/v2_final_v2, manifest sha256 199a1eb080564c190d6cd425d97a589661c1eac7d9d0afca5d4d528dfb958cf4) was not confirmed and stays on disk for the record.
Manifest v3: frozen_manifest_v3.sha256, sha256 74467b333579a2d929a34c31959eda98be4d6ae422d19300451567c953ad8883. Scope: v1 files, the v1 manifest, the R1 v3 tables here and r2_targets/propagation_ciscoord_v3. The B0 arms have their own manifest.
Code: r2_targets/r2_cis_v3.py (sha256 6a82b0f3656fc1db914c805b93c16509b8625a4b8be2ad2a8a787793089d6ebc), job 7941659.

## Why v3 adds z > 0 and >= 1 shared edge
The Cicero excess percentile is stratified by library group, so >= 0.90 does not imply positive excess. In v2 the stratified percentiles admitted negative-z pairs: 11 of the 19 added pairs had z <= 0 and 10 had no shared edges, and 5 of the 6 transfer edges came from pairs with z <= 0. v3 excludes them; cis_excluded_z_or_no_shared.tsv lists the 18 candidates removed (all z <= 0, 12 with no shared edges).

## Order of operations
1. Qualify: stratified Cicero excess percentile >= 0.90, one other view-1 metric >= 0.90, excess z > 0, >= 1 shared edge.
2. Loop test (p <= 0.05 and >= 3 looped edges).
3. Batch guard: a low-low pair may only carry "cis-coordinated (loop-supported)"; otherwise it stays "co-localized", flag batch_guard_fail, w 0, no transfer. High-high and high-low pairs are "cis-coordinated (loop-supported)" if loop-enriched, else "cis-coordinated", w 0.25. Rationale: 42 of the 64 preview pairs were low-low, and a shared library signature can drive both Cicero excess and overlap, whereas Hi-C is external to the libraries.
4. Per-TF cap of 5 by Cicero excess z, on the surviving pairs.
5. Tightened local support at propagation (recipient Btilde > 0 on >= 2 elements of the set, or >= 1 when the set has one).

## Result
64 prequalified, 18 excluded, 46 qualify: 8 added (cis-coordinated, w 0.25), 0 loop-supported, 33 batch_guard_fail, 5 keep their existing class.
Added: AKAP8L-DDIT3, CHAMP1-ZNF703, CTCF-FOXJ3, CTCF-SAFB, FOXC1-RBBP7, GLYR1-STAG2, RBBP7-XPA, SAFB-XPA.
Transfer: 1 new edge, ZNF703 <- WIZ_ZNF644_broad_domain (via CHAMP1), 377 genes, local-support survival 0.426. In-recipient-top-1,000 rate 0.154, against 0.275 for matched non-partner recipients.

The cis-coordinated classes were pre-specified and run; under rules that exclude batch and negative-excess pairs they contain 8 pairs and transfer targets to one TF, so the cis layer is reported as a structural layer (co-localized and coordinated edges) rather than a target-transfer layer at this depth.
