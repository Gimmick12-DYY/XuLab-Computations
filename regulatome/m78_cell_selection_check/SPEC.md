# m78: is the Perturb-seq gold standard weak because only the top 25 % of cells are used? (spec, 2026-12-14, written before any number)

User (2026-12-14, project chat): "I think one reason of having a lame gold standard here may be the fact that we only use that top 25% cells maybe? Should we just use everything instead"
The benchmark is NOT changed here; it stays the top 25 % until he decides. (m23 compared top 25 % with all cells before, with reliability after removing gene means and the >= 10 % control-detection genes; the own-vs-others test below is new.)

## Cell selections
Per knockdown unit (the TF, or each construct for TFs with two guide pairs; >= 25 cells, as m23): top 25 % (m23 top25_own cells, read from cell_selection.tsv.gz; must reproduce z_top25), top 50 % (same ranking: sgRNA UMI percentile within the 10x lane, round(50 %) of the TF's cells, contains the top 25 % cells), all cells, and random 25 % of all cells (10 draws, as many cells as the top 25 %). Same z as m23 / m75 for all: mean log1p CP10k of the cells minus the lane-weighted mean of all non-targeting cells, over the standard error; mean over a TF's units; 11,228 genes; own gene removed.
TF sets: "common" = TFs usable in every selection; "all usable" = every TF usable in that selection.

## Readouts per selection
a. Cells per TF (median, range); fold of the TF's own gene (mean CP10k in the cells / lane-weighted control mean, mean over units on the log scale; median over TFs).
b. Targets at |z| >= 2 and >= 3: total, median per TF, real / chance. Chance = 10 draws of control cells with the unit's lane composition against the remaining controls (m67 Amendment 3 method). Random 25 % uses the chance of the top 25 % (same cell numbers).
c. Split halves (cells and controls both split, 20 splits, the m75 / m77 A1 method; genes that are no TF's own gene): Spearman of half 1 of knockdown i with half 2 of knockdown j; own, others, gap = own - others, own first / top 5 in its row, permutation p (10,000). At full cell number, and at equal cell number (each unit thinned at random to its top-25 % cell count before splitting, new draw per split; common TFs).
d. Stage 1 links: precision, recall, base rate at |z| >= 2; observed in-both / mean of 1,000 margin-kept link swaps between TFs (m69 B2, burn 20,000, thin 300, seed 20261211) with one-sided p. One swap chain per TF set, read for every selection.
e. Reads within 10 kb of the TSS vs signed z: median rho own, median of the mean rho with the other knockdowns; the TF x TF matrix diagonal vs off-diagonal with permutation p.
f. Per TF: own split-half value and own - others for each selection.

## Decision rule, fixed now
"Clearest own-TF signal" = the selection with the largest own - others gap in c on the common TFs BOTH at full cell number AND at equal cell number. If two different selections win, say so: more cells then help by number, or the top 25 % by knockdown strength, and it is a trade-off. Gaps are compared with a 95 % interval of the paired difference (10,000 TF resamples). d and e are reported but not used to choose, because choosing the gold standard by how well it agrees with our binding would be circular.
Checks: top 25 % z equals z_top25 (max difference < 0.01); its m69 B2 ratio equals the m69 value.

Outputs: out/cell_selection_check.xlsx; Mac perturbseq_matrix/stage2_ml/; Figure5/cell_selection/own_vs_other_by_cell_selection (slide, paper).

## Amendment 1 (2026-12-14, before any number): control cells matched to the selected cells
Reason: with the top 25 % cells the split halves of DIFFERENT knockdowns correlate at 0.19, with all cells at 0.00. The selected cells are compared with all non-targeting cells, which are not selected by sgRNA count. Asked for through the project chat after the m78 report.
Same cells, same z formula, 63 TFs, 20 splits; only the control cells change:
- V1 "same cut": control cells in the top 25 % of the controls of their lane by sgRNA UMI.
- V2 "guide matched": lane x 20 equal control strata of sgRNA UMI take the place of the lane, so each knockdown cell is compared with controls of its lane and sgRNA count (strata under 20 controls go to the nearest larger one; lanes with under 500 controls get one stratum per 25 controls, added after the first job stopped on such a lane, before any number).
- V3 "total matched": the same with total UMI per cell.
V2 and V3 are also run for all cells. Readouts a-f as before; chance = draws from the same control strata; split halves split the controls within the strata. At equal cell number the top 25 % is its own reference, so only the all-cell rows change.
Description of the cause, no test: high-sgRNA (top 25 % of the lane) against the other control cells, and selected against not selected knockdown cells: total UMI, genes detected, sgRNA UMI; genes with the largest lane-adjusted difference between the two control groups; Spearman of that difference with the mean top-25 % z over TFs.
Reading, fixed now: the shared signal is put down to the control mismatch if the other-TF value falls from 0.19 to below 0.05 in V1 or V2 (V3: through total UMI). Gaps are compared as in the main spec. The benchmark stays top 25 % until the user decides.
