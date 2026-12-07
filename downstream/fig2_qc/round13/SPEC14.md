# Round 14: tornado with the shared layer removed (declared 2026-12-07, before any result)
User (03:44Z): "Continue working on how to retrieve the robustness... This is not what we expected". In every tornado so far
(rounds 11, 13a) our raw CPM peaks highest at the MAZ (CpG promoter) block for every TF: shared accessibility dominates.
The one recipe that gave a diagonal (round 3 summit-group, p = 0.006) subtracted the 79-TF leave-one-out pool. Round 14
puts that subtraction into the tornado and also removes promoters.
- Rows: round 11 DESeq2 ChIP-differential peaks at padj < 1e-5, LFC > 1 (13a), with that ChIP's summit; up to 1,000 per
  ChIP by LFC, sorted by own ChIP signal. Two row sets: (A) all, as 13a; (B) distal only: summit > 1 kb from any GENCODE
  v46 basic transcript TSS (rows re-picked after the exclusion).
- Tracks: bulk ChIPs (grey, as before) and, for each of our 6 TFs, CPM_TF - CPM_pool, pool = the other 78 TFs' 5' ends
  pooled (CPM of the pool), +-2 kb at 50 bp (diverging colour, 0 = white).
- Block score (our TF i x block b): log2(centre/flank)_TF - log2(centre/flank)_pool on the block-mean CPM profiles,
  centre = +-100 bp, flank = 1-2 kb both sides (round 3 recipe applied per block). Own-block rank per TF; diagonal
  statistic = mean(diag) - mean(off-diag), null = all 720 column permutations (no-CTCF 5x5: 120).
- Same score with raw CPM only (no pool) reported for comparison.
Outputs: fig2_tornado_poolsub_q1e5, fig2_tornado_poolsub_q1e5_distal; round13/r14_*.tsv. Script r14_poolsub.py.
