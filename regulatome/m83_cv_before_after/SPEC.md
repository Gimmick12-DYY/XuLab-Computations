# m83: expression before / after knockdown, coefficient of variation of linked vs random genes, all cells (spec, 2026-12-14, written before any number)

User, 2026-12-14 20:37Z: "after we get everything, we should calculate the variation coefficient right? side by side, one is the predicted targeted gene from our ABC modeling, the other is the randomly selected equal amount of the genes that are not our predicted gene, and we calcualte the varaition coefficient right?". Same question as m65 / m65b (2026-12-07), now with all knockdown cells. First run: DRAFT on the current Stage 1 links. Final runs: each ABC setting kept after the m81 comparison.

## Data
- Mean CP10k per gene: control = control cells weighted by the lane composition of the knockdown cells; knockdown = all cells of the TF's guides (units of at least 25 cells, averaged; HP1 = CBX1/3/5, ZUFSP = ZUP1). Own gene left out. 77 TFs, genes tested in m82.
- L = genes linked to the TF. R = the same number of genes drawn at random from the TF's non-linked genes (what the user asked for). No expression-matched set. 1,000 draws per TF (default_rng(20261214 + TF number)).
- TFs linked to so many genes that too few non-linked genes are left: both sides are cut to the size that is available (L by a random draw as well). TFs linked to more than half of the tested genes are flagged, and pooled values are given with and without them.

## Measures
1. Per gene: CV between the two conditions = SD (ddof 1) of (control, knockdown) / their mean (m65b). Per set: median.
2. Per set: CV across genes of the fold change (knockdown + 0.1) / (control + 0.1) = SD / mean (m65).
Per TF: L, mean and 2.5-97.5 % of the draws for R, ratio L / R. Pooled: median over TFs, the same per draw (interval, p = (1 + draws >= observed) / 1001), number of TFs with L above the mean of R. Groups: all with links, development, held out, broad, others, without the flagged TFs. TFs without links have no set L and are listed as such.
Median control expression of L and R is given beside the CV, because CV depends on expression level.
Swap reference (workbook only): the median CV of every other TF's gene list read in this TF's knockdown.

## Reading, fixed now
Linked genes change more than random genes if L / R is above 1 with p < 0.05 in development and held-out TFs. It is TF-specific only if the own list is also above the other TFs' lists.

## Figures (slide and paper; png, pdf, svg)
before_after_scatter: control vs knockdown CP10k, log scale, linked #D98C1F above random (draw 1 of R) #9A9A9A, for NRF1, the TF with the median L / R, and the held-out TF nearest to the held-out median (ties by name). cv_per_tf: per-TF median CV, L against R. Nothing in the deck.

## Change (2026-12-14, before any number)
User, 20:40Z: "we are just getting random ones, why are you still do this matching?". The first version of this spec also had an expression-matched random set; it is removed everywhere and was never computed.
