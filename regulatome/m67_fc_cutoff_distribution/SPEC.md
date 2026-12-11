# m67 fold-change cutoff distribution (2026-12-09, written before any number)

User: the literal 50 % rule (up >= 1.5x or down <= 0.5x) gives 1,859 targets, median 10 per TF: "That's too little right? Can you get me a distribution so that I can judge on the cutoff".

Fold change: the m50 / m57 / m65b measure. log2FC = mean over the TF's knockdown units of log2((mean CP10k in top-25% sgRNA cells + 0.1) / (GEM-weighted control mean CP10k + 0.1)); 63 TFs x 11,228 Stage 1 genes (OK mask, own gene removed). Stage 1 links = 183,470 (m57 q <= 0.05, promoter + ABC + 10 kb).

1. Histogram of log2FC over all OK TF x gene pairs and over the linked pairs, each as share of its pairs, log y; lines at up 1.1, 1.2, 1.3, 1.5, 2 and down 1/1.1 ... 1/2, plus 0.5 (literal down). Ticks labelled as fold (0.5x, 0.67x, 1x, 1.5x, 2x).
2. Bar chart in the m55 median_genes_per_TF_by_score form: x = cutoff c in {1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2}, y = median targets per TF over 63 TFs, up (>= c) and down (<= 1/c) side by side, value above each bar.
3. Workbook: per cutoff and direction (up, down at 1/c, either) plus literal rule: total targets, median / mean / min-max per TF, TFs with >= 10 and >= 50, share of all pairs, in both with Stage 1 links, precision, recall; percentiles of log2FC (1, 5, 25, 50, 75, 95, 99 %) for all and linked pairs; per TF x cutoff counts.
4. (add-on, separate script) Noise reference: per TF, 10 draws of control cells with the same number and GEM composition as its knockdown cells; fold change of the drawn cells against the remaining controls of those GEMs; median genes per TF passing each cutoff by chance. Grey bars in a second version of figure 2; columns in the workbook.

Style: Arial, palette C (up #C8553D, down #3B6FB6, linked #D98C1F, all pairs grey), slide and paper versions, no explanatory text on panels. Descriptive only; no rule is adopted here.

## Amendment 1 (2026-12-09, written before any number): global shift check
Concern: the knockdown fold changes are shifted down as a whole (median 0.96x); a global shift alone lowers up counts and raises down counts against a chance reference centred near 1.
A. Centred recount: per TF divide all fold changes by that TF's median fold change over its OK genes; same for every chance draw with that draw's own median. Median targets per TF, real vs chance (median of 10 draws), up / down / either at the 9 cutoffs. Per-TF median fold change: median and min-max over 63 TFs, real and chance draws.
B. Source of the shift: per knockdown unit, mean total UMI per cell and median genes detected per cell of its top-25 % cells vs the lane-matched control cells (lanes weighted by the unit's cells per lane, as the fold-change reference); ratio per TF (mean over the TF's units); median, range, Spearman with the per-TF median log2 fold change.
C. At 1.25x, 1.3x, 1.4x, four versions (raw either, raw down, centred either, centred down): total targets, median per TF, TFs with >= 50, split-half reproducibility from m66 out/halves.npz (share of half-A targets also called in half B, pooled, 10 splits; halves centred by their own per-TF median in the centred versions), Stage 1 in both / precision / recall (183,470 links).
Outputs: extra sheets in out/fc_cutoff_distribution.xlsx; plots/median_targets_per_TF_by_fc_cutoff_centred_with_noise_{slide,paper}. Scripts m67_shift_stream.py (snapatac2 env, B cell stats) and m67_shift.py.

## Amendment 2 (2026-12-09, written before any number): chance level of split-half reproducibility
For the 12 rows of C (1.25 / 1.3 / 1.4x x raw either, raw down, centred either, centred down) and for the literal rule, symmetric 1.5x and |z| >= 2 (per half, m66 a), from the same 10 m66 splits: (1) share of a half's tested genes that are called targets (mean over halves, splits and TFs; also the half-A-weighted version, which is the pooled repeat share expected if the halves' calls were independent); (2) reproducibility / that share. Noise-only reference: per unit, two disjoint control-cell draws with half the unit's cells per lane each, both against the remaining controls of those lanes (10 draws, seed 20261210), same repeat share per cutoff and version. Sheet C_repro_chance. Scripts m67_repro_stream.py (snapatac2), m67_repro.py.

## Amendment 3 (2026-12-09, written before any number): |z| on the same scale (comparison only; the benchmark stays centred 1.25x)
1. Chance count for |z|: the same 10 control-cell draws per unit as Amendment 1 part 4 (seed 20261209, same draw order, so the same cells), z as m23 / m66: (mean log1p CP10k of the drawn cells - lane-weighted mean of the remaining controls) / sqrt(sum over lanes of (n_g / n^2 + n_g^2 / n^2 / N_g) * control variance_g), N_g = remaining controls; control variance from all controls of the lane. Units combined as m57 (mean over units). Median genes per TF with |z| >= 2, 2.5, 3, up and down, beside the real counts; total by chance and its share of pairs.
2. Control halves for |z| >= 2, 2.5, 3: the same 10 half-pair draws as Amendment 2 (seed 20261210, same order); repeat %, expected % if independent, ratio; beside knockdown halves (m66 halves.npz z_a / z_b).
3. Size-matched comparison: the |z| cutoff giving ~98,222 targets and the centred fold-change cutoff giving ~63,954 targets (quantiles over OK pairs); for each, and for |z| >= 2 and centred 1.25x as reference: targets, chance total, knockdown-halves repeat / expected / ratio, control-halves ratio, Stage 1 in both / precision / recall (183,470 links).
Sheets Z_chance and Z_vs_FC_matched. Scripts m67_z_stream.py (snapatac2), m67_z.py.

## Amendment 4 (2026-12-09, written before any number): combined rules and noise by expression (comparison only)
Rules: centred FC >= 1.25x or <= 0.8x AND |z| >= 2; centred FC >= 1.5x or <= 1/1.5 AND |z| >= 2; |z| >= 2 alone; centred 1.25x alone. Direction from the centred FC (agrees with the sign of z where both pass; disagreements counted). Same control-cell draws (Amendments 1-3) and same m66 splits. Per rule: total, share of pairs, median per TF up / down / either, TFs >= 50, chance total (mean, range) and real / chance, knockdown-halves repeat / expected / ratio, control-halves ratio, Stage 1 in both / precision / recall (183,470 links), base rate.
By control-expression decile (per TF deciles of the lane-matched control mean CP10k, pooled over TFs): share passing centred 1.25x and share passing |z| >= 2, knockdown and control-cell draws (mean of 10).
Sheets Combined_rules, By_expression_decile. Script m67_comb.py.

## Amendment 5 (2026-12-09, written before any number): Stage 1 by control-expression decile (comparison only)
Per-TF control-expression deciles as Amendment 4 (By_expression_decile). For each decile, deciles 8-10 and 9-10 pooled, and all: under |z| >= 2 (main), |z| >= 3, centred FC 1.25x; real targets and the control-cell chance calls (mean of the same 10 draws): pairs, targets, base rate, linked pairs, share linked, in both, precision, recall, precision / base rate, recall / share linked. Share of the 183,470 Stage 1 links per decile. Deciles 9-10, |z| >= 2: per-TF recall / share linked (median, TFs above 1, TFs with links and >= 10 targets). Sheet Stage1_by_expression_decile. Script m67_s1dec.py.

## Amendment 6 (2026-12-11): one figure, raw vs centred cutoff counts with the overall shift
Display only, no new numbers beyond those of Amendment 1. Script m67_shiftfig.py (cobinding env), sbatch run_shiftfig.sbatch.
- Top left "Fold change as measured": median target genes per TF by cutoff (1.1-2x; up >= cutoff red #C8553D, down <= 1/cutoff blue #3B6FB6), control-cell chance (median over the 10 draws of the per-TF median) grey beside each, values above bars.
- Bottom left "Each TF centred on its own median fold change": same, after centring each TF (and each control draw) on its median log2 fold change over its testable genes; same y limits as the top panel.
- Right "Overall shift": per-TF median fold change over all testable genes, knockdown (63 dots) beside control-cell draws (per TF median of its 10 draws; all 630 draws in light grey), box plots behind, dashed line at 1; the most shifted TFs labelled.
- Arial / Liberation Sans, palette C, slide (labels >= 12 pt) and paper versions, live text in PDF / SVG. New files plots/fc_cutoff_raw_vs_centred_with_shift_{slide,paper}.{png,pdf,svg}; nothing overwritten.

## Amendment 7 (2026-12-11): why so few 2-fold changes
Check of the stated reasons (partial knockdown, pseudocount, averaging). Benchmark unchanged (|z| >= 2). Script m67_large.py: "stream" step (snapatac2 env) reads raw counts once; "finish" step (cobinding env). sbatch run_large.sbatch.
1. Pairs with fold change >= 2 / <= 0.5 and >= 1.5 / <= 1/1.5, up and down, total and median per TF, under: (a) current (mean CP10k, pseudocount 0.1); (b) pseudocount 0.01; (c) no pseudocount, genes with control mean CP10k >= 0.1 and >= 0.5 only; (d) pseudo-bulk ratio of summed raw counts (knockdown cells' summed counts / their summed depth vs the lane-matched controls' summed counts / summed depth, GEM-weighted as m50; tiny 1e-3 CP10k only to avoid 0/0, pairs with both sides 0 not counted). Units combined per TF as m57 (mean log2 over units). Chance: the same 10 control-cell draws as Part 4 (same seed 20261209 and call order, so the same cells), each definition recomputed.
2. Counts by the TF's control-expression decile for (a) and (d).
3. On-target: fold change of each TF's own gene in the top-25 % cells, (a) and (d) definitions; median, range, TFs below 0.5x and 0.25x, five weakest and five strongest.
4. Largest effects among genes with control CP10k >= 0.5: top 30 pairs by |log2 FC| (a), with FC (a) and (d), z, control CP10k, Stage 1 link; TFs with the most >= 2x / <= 0.5x genes.
5. Figure fc_large_effects_expressed_genes_{slide,paper}: histogram (log y) of log2 FC (a) for genes with control CP10k >= 0.5, knockdown vs the control draws (mean count per draw), lines at 0.5x and 2x, the TFs' own genes in a strip below. Numbers as sheet Large_effects (+ Large_effects_by_decile, Large_effects_top30, Large_effects_on_target) in fc_cutoff_distribution.xlsx.
