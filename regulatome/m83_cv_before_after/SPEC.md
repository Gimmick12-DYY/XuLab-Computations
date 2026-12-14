# m83: expression before / after knockdown, coefficient of variation of linked vs random genes, all cells (spec, 2026-12-14, written before any number)

User, 2026-12-14 20:37Z: "after we get everything, we should calculate the variation coefficient right? side by side, one is the predicted targeted gene from our ABC modeling, the other is the randomly selected equal amount of the genes that are not our predicted gene, and we calcualte the varaition coefficient right?". Same question as m65 / m65b (2026-12-07), now with all knockdown cells. First run: DRAFT on the current Stage 1 links. Final runs: each ABC setting kept after the m81 comparison.

## Data
- Mean CP10k per gene: control = control cells weighted by the lane composition of the knockdown cells; knockdown = all cells of the TF's guides (units of at least 25 cells, averaged; HP1 = CBX1/3/5, ZUFSP = ZUP1). Own gene left out. 77 TFs, genes tested in m82.
- L = genes linked to the TF. R = the same number of genes drawn at random from the TF's non-linked genes (what the user asked for). No expression-matched set. 1,000 draws per TF (default_rng(20261214 + TF number)).
- TFs linked to so many genes that too few non-linked genes are left: both sides are cut to the size that is available (L by a random draw as well). TFs linked to more than half of the tested genes are flagged, and pooled values are given with and without them.

## Measures (changed 2026-12-14 20:53Z, before any number of this version)
User: "we shouldn't be compute the CV of two means", "we are calculating CV based on all the genes", "because genes could be up and down regulated right??". The per-gene CV of two means is removed.
One value per gene set, across its genes (ddof 1):
1. Main: CV of the fold change (knockdown CP10k + 0.1) / (control CP10k + 0.1) = SD / mean.
2. SD of log2 fold change.
3. CV of expression in control cells (before) and 4. in knockdown cells (after).
Per TF: L, median and 2.5-97.5 % of the 1,000 draws of R, ratio, p = (1 + draws at or above L) / 1001. Pooled: median over TFs, the same per draw; number of TFs with L above the median of R; all, development, held out, broad, not broad, without TFs linked to over half.
Link settings: current Stage 1 links; own reads + own peaks at the same list size per TF as the current links (top genes by score, as in the m81 tests); own reads + own peaks by its rule (share >= 0.02, >= 5 reads). Denoised ATAC later.
Description only: median control expression of L and of the non-linked genes.

## Reading, fixed now
Linked genes change more than random genes if L / R is above 1 with p < 0.05 in development and held-out TFs. 
## Figures (slide and paper; png, pdf, svg)
before_after_scatter: control vs knockdown CP10k, log scale, linked #D98C1F above random (the draw whose fold-change CV is nearest to the median draw) #9A9A9A, each panel with its fold-change CV, for NRF1, the TF with the median L / R, and the held-out TF nearest to the held-out median (ties by name). cv_per_tf: fold-change CV per TF, L against the median of R. Nothing in the deck.

## Change (2026-12-14, before any number)
User, 20:40Z: "we are just getting random ones, why are you still do this matching?". The first version of this spec also had an expression-matched random set; it is removed everywhere and was never computed.
