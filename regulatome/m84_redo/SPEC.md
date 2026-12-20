# m84: one script set that redoes Figure 5 on the chosen ABC links and the all-cell benchmark (spec, 2026-12-14, before any run)

User (2026-12-14 20:20Z): "Yes when we have the new ABC modeling links and the new knockdown standards, let's regerate the whole stuff, you may delete the old ones then".
Not started until the user has chosen the links (current ABC, own binding, or denoised ATAC). Nothing old is deleted by these scripts.

## One input, read by every step
`run_all.sh <links>` builds out/<links>/features.npz first, with the same keys and shapes as m64 features.npz, so the existing step scripts run on it unchanged (paths swapped in memory, as m77_all_cells.py does):
- TFs, genes, z, OK: m82 all-cell benchmark (77 TFs, 11,228 genes). Split split_v2; chromosome folds as m64; TF folds: the 43 development TFs keep theirs, the added development TFs are spread over the 5 folds by peak number with the same rule and seed, before any fit.
- Links and per-gene link features (14 columns of m64) from the chosen link table; element intervals are kept in links.tsv.gz (TF, gene, element, score, reads, distance, own promoter), the table the gene-locus figure reads.
- No RNA-seq column is used in any step.
Check before anything else: with the current links, the 63 shared TFs must give back the m64 link matrix exactly, and the 77 TFs the m82 links.

## Steps, in order (each a Slurm job that waits for the one before it)
1. Stage 1 report: precision, recall, base rate at |z| >= 2 and >= 3, TF-swapped reference, per-TF table (as m82).
2. Cutoff and links sweep (as m70_sweep).
3. Before / after knockdown plots (as m70).
4. ChromHMM class and direction (as m72), without the RNA rungs.
5. Binding vs response correlation and predicted x actual matrix (m74, m75, m76).
6. Stage 2 rungs without RNA and the panel gain (m77: own TF, + ATAC, + panel totals, + 79 TFs, + relations; gain curve).
7. TF-TF and TF-gene networks (m79).
8. Figure 5 panels that read the links.
9. CV of the linked genes beside random genes (m83).

## Rules
- Definitions, seeds, model settings and declared readings of each step stay as in its own SPEC; only links, TF list and benchmark change. The top 25 % cells are not repeated.
- Every step prints its counts first and stops if a check fails. Outputs go to m84_redo/out/<links> and plots/<links>, then to the Mac at the same names as before.
- Old outputs are listed with their replacement in out/<links>/replaced.tsv. They are removed only after the new ones have been looked at and the user has said so.
- The test TFs have been scored before with other links, so this is a repeat on them, not a first look; the report says so.

## Amendment 1 (2026-12-14, before any run): candidate links frozen, steps completed
Nothing but the link tables is run until the user has chosen. Link sets, the one parameter: own, current, dn.
- own (candidate): elements = the TF's lab MACS2 peaks (q <= 0.05, summit +/- 250 bp) and TSS +/- 250 bp of every gene, merged; a link = ABC share >= 0.02 and >= 5 own reads (fragment ends) in the element; activity = own reads; Hi-C contact as in m2c; elements that are another gene's promoter left out of the links, a gene's own promoter kept. No 10 kb rule is added: the tests in m81 (own cutoff) did not use one. Source m81_tf_abc/out/links/<TF>.E-peak.A-own.npz.
- current: the m82 links (q <= 0.05 summit in an ATAC element with ABC score >= 0.02, plus summits within 10 kb of the TSS).
- dn: the version picked by the m81 rule, its own cutoff.
Files: out/<links>/links.tsv.gz (all 79 TFs; TF, chrom, start, end, gene, TSS, share, own reads, distance, own promoter) and out/<links>/features.npz (77 TFs; keys Z, OK, FA, abc_names, tfs, genes, tf_set, tf_fold, chrom_fold). No RNA-seq key and no fold-change key is written, so a step that asks for one stops.
FA columns for own: link; own_promoter and distal_abc from the two kinds of element; window_10kb, n_peaks_10kb = linked elements with the middle within 10 kb; n_bound_abc_elements, abc_sum, abc_max = number, summed and largest share of the linked elements; distal_element_dist_min, summit_tss_dist_min = smallest distance (1e6 when none); signal_max, signal_sum = own reads of the linked elements per million; signal_x_abc_max; neglog10q_max is not defined for this rule and is 0.
TF folds: the 43 keep theirs; the 10 added development TFs are sorted by number of linked elements, then name, and spread over the 5 folds with seed 20261207.
Checks: own links give the m81 gene lists (77 TFs, 373,365 TF-gene pairs); current gives the m82 links exactly and, for the 63, the m64 columns.
Steps, completed list: 1 Stage 1 report (pooled, per TF, list sizes, base rate, swapped TFs); 2 cutoff sweep (share 0.01 / 0.02 / 0.05, reads 2 / 5 / 10; |z| 2 and 3) and element padding (0, 250, 500, 1,000 bp); 3 before / after knockdown; 4 CV across genes, linked beside plain random; 5 ChromHMM class and direction; 6 predicted x actual matrix; 7 panel gain S1, C1, C2, S2, S3 and gain curve; 8 TF-TF and TF-gene networks; 9 hub overlap and hub edge support (Hi-C supported edges, 5 kb rule, references of m81 amendment 10); 10 Figure 5 panels that read the links.
New outputs: m84_redo/out/<links>, m84_redo/plots/<links>; on the Mac a new folder beside the old ones (Figure5/redo_all_cells_<links>). This replaces "at the same names as before" above: nothing old is overwritten.

## Amendment 2 (2026-12-14, before any of these numbers): how long may a TF's gene list be?
Yuyang picked own binding for the redo (card, 22:21Z), then objected to RBBP4 at 100 % recall (its list holds nearly every gene). The redo waits until a list rule is chosen. Nothing here picks a rule.
Benchmark: all cells, |z| >= 2, 77 TFs, 11,228 genes, own gene left out. Settings: current ABC (m82 links); own binding (own reads on own peaks, out/own); denoised ATAC (E-dn fe A-dn, Stage 1 rule).
Gene score = sum of the ABC shares over the elements linked to the gene (share >= 0.02; own binding also >= 5 own reads). In the current ABC file a gene's own promoter counts as 1; genes that are linked only by the 10 kb rule score 0 and come last. Ties: larger strongest signal (own reads per million for own binding, peak signal otherwise), then a fixed random order.
Because a share says how much of the gene's signal sits in the linked elements and not how strong the binding is, own binding is also ranked by a second score: sum of own reads x contact over all elements (the score used for the same-list-size tests of m81). It is reported beside the first one.
1. Top N genes per TF, N = 250, 500, 1,000, 2,000; a TF with a shorter list keeps it and is counted.
2. Own binding, share >= 0.02, 0.05, 0.10, 0.20 with >= 5 reads; and the 0.02 list cut to the best 5,614 genes (half of all) when longer.
3. Per rule: genes per TF (median, largest, TFs over half of all genes), pooled and median precision and recall, observed / swapped (20,000 burn-in trades, 1,000 samples, one-sided p), development and held-out precision, TFs above their base rate.
4. Precision by rank in the list: 1-100, 101-250, 251-500, 501-1,000, 1,001-2,000, 2,001-5,000, over 5,000; all, broad 10 and other TFs. Long lists belong to few TFs with their own base rates, so each group also gets the base rate of its TFs (weighted by links) and the same genes scored on the other TFs' knockdowns, each relative to that knockdown's base rate.
Many rules are compared, so a single p below 0.05 is not a finding. If a rule is chosen from these numbers it should be chosen on the development TFs.

## Amendment 3 (2026-12-14, before any of these numbers): the list rule, and the steps as they will run
Yuyang picked "Top 1,000 genes per TF" (card, 22:35Z) on own binding (card, 22:21Z). Link sets: own_top1000 (the result) and current_top1000 (beside it in the steps that compare link sets: 1 to 4 and 9).
- Rule: links of out/own (peaks q <= 0.05 or promoters, share >= 0.02, >= 5 own reads). Genes ranked within the TF by the sum of the shares of their linked elements; ranks 1 to 1,000 kept with all their linked elements; a TF with fewer genes keeps its whole list. Ranks of the 77 TFs are those of amendment 2 (out/list_rules/ranks.npz). Ties (score equal to 6 decimals): larger strongest signal, then the fixed random order (seed 20261214); the number of TFs with a tie across rank 1,000 is printed.
- The TF's own gene is not tested in its knockdown, so it is never ranked and its links are left out. The two TFs without a knockdown are ranked the same way over all other genes.
- features.npz: the 14 link columns are set to "no link" for genes that are not kept. All other keys as in out/own.
1. Stage 1: pooled and per-TF precision, recall, list size, base rate, swapped lists (20,000 burn-in, 1,000 samples), |z| 2 and 3. The per-TF figure shows the list size under precision and recall.
2. Sweep, each cut to the top 1,000: share 0.02 / 0.05 / 0.10 / 0.20 with >= 5 reads; reads 2 / 5 / 10 with share 0.02; and top 250 / 500 / 1,000 / 2,000. Share 0.01 and the element padding of amendment 1 are dropped: the saved link files start at 0.02 and one element set, so both need the ABC build to be run again. The rule was chosen after amendment 2 was seen on all TFs, held-out ones included, so the sweep is a description, not a selection.
3. Before / after; 4. CV, linked beside the same number of plain random genes, 1,000 draws (m83 code); 5 to 8 as amendment 1 on own_top1000 only (no RNA input); 9. hub overlap, hub edge support on Hi-C supported edges (m81 amendment 10: 5 kb rule and its three references) and the super-enhancer browser. Binding vs response correlation (m74, m75) does not read the links and is not repeated.
Panel gain: the panel's link matrix is the top-1,000 one, so "linked by N other TFs" is capped in the same way for every TF.

## Gene cap per TF, three models (m84_list_cap.py, 2026-12-15)
Descriptive table, the rule stays top 1,000. Caps 250, 500, 1,000, 2,000, 3,000, 5,000 and none, same ranking. Same 69 TFs for the old ABC, Binding-BC and denoised ATAC-BC; all 77 TFs for Binding-BC. Pooled precision and recall (all cells, |z| >= 2), random lists of the same sizes (expected value), and lists swapped among TFs (10,000 permutations, one-sided p).

## Activity cutoff sweep, own-binding model (m84_activity_sweep.py, 2026-12-15)
Written before any number. Diagnostic, the final rule stays as it is. One factor at a time from the current rule (own peaks q <= 0.05, all promoters as elements, at least 5 raw reads, share >= 0.02), no cap and top 1,000.
- Peaks q 0.01, 0.001. Promoters only when a summit window (+/- 250 bp) of the TF overlaps the promoter window. At least 10, 20 raw reads.
- Own background: reads of the element at least 2x, 4x the TF's genome-wide expectation (all own read ends / 2.7e9 x element length), on top of the 5-read floor (alone it would pass single reads in shallow TFs).
- Share 0.05, 0.10. Reads x contact at or above the 75th, 90th percentile of the TF's own candidate pairs (kept element rule, at least 5 reads) in place of the share; genes then rank by summed reads x contact.
- Combined strict: q 0.01, promoters with an own peak, 4x own background, share 0.05.
- Peak or promoter filters rebuild the elements, so the share is taken over the remaining elements. The promoter rule (a promoter element links only to its own gene) stays.
- Per setting: TFs with links, pairs, median genes, TFs linking over half of the tested genes, precision, recall, expected recall of random lists of the same sizes, swap ratio and p (10,000 permutations among TFs with links). On the 69 TFs, the 26 TFs with the most targets (strongest third, as m85), and all 77. 13 settings are compared, p values are not corrected.
- Checks: the current rule must give the final lists back exactly.

## Percentile cutoffs, own-binding model (m84_percentile_sweep.py, 2026-12-15)
Written before any number, at the owner's request: a percentile per TF in place of fixed numbers. Diagnostic, the final rule stays. Each TF keeps its own top 75, 50, 25 or 10 %, in one of four ways:
- elements by reads: percentile of the reads of the TF's elements that hold at least one read; this replaces the 5-read floor, share >= 0.02 stays;
- links by share, links by reads x contact: percentile within the TF's links of the current rule (5 reads, share >= 0.02);
- genes by summed share: the top part of the TF's current gene list.
Peaks, promoters, contact and the share denominator stay as now. Genes rank by summed share. Values equal to the cutoff are kept. Same readouts as the cutoff sweep, no cap and top 1,000. 16 settings are compared, p values are not corrected.

## Percentile cut by model (m84_percentile_cut.py, 2026-12-15)
Written before any number. Per TF, rank its linked genes in the uncapped list by the gene score of the final rule (summed ABC share) and keep the top 75, 50, 25, 10, 5 % of that TF's own genes (rounded up) in place of a fixed 1,000. Old ABC, Binding-BC, denoised ATAC-BC on the same 69 TFs; Binding-BC also on all 77; a second Binding-BC ranking by summed reads x contact. The 26 TFs with the most targets separately. Readouts as in the cap table. The final rule stays.

## Edges shared by several TFs (m84_edge_multiplicity.py, 2026-12-15)
Written before any number; descriptive, no figure changes. Coordinated-binding edges and ABC links are called per TF, so the same place can be counted several times. Here both are also counted once.
- Edges: Hi-C supported edges of m81 amendment 10 (over 25 kb, or drawn in the chr19 hub). Distinct edge = the pair of 10 kb bins of the two ends (the Figure 3 node rule), whatever the TF. Groups: chr19 super-enhancer hub (the drawn edges), hub edges, all edges; the last two also without ETS2 and RBBP4.
- Links: own binding and old ABC, all links and top 1,000. Same-TF support = a link of a TF of the edge, from an element on one end to a gene that starts within 5 kb of the other end. Any-TF support = the same with any of the 79 TFs. Common gene = both ends linked to one gene by the same TF.
- Multiplicity: TFs calling a distinct edge; TFs whose own links support it.
- Reverse: share of the links with the element within 5 kb of one end and the gene start within 5 kb of the other end of one edge, of the same TF or of any TF. chr19: element and gene start inside chr19:430,000-1,950,000. Distinct pair = 5 kb bin of the element x gene. Also for links over 25 kb alone, because an edge is over 25 kb.

## Stricter target rules (m84_target_rules_build.py, m84_target_rules_eval.py, 2026-12-15)
Written before any number, at the owner's request ("more stringent on the Perturb-seq definition ... maybe the log2(|FC|) >= 1.5"). Diagnostic, the benchmark stays |z| >= 2. The request can mean 1.5x or |log2FC| >= 1.5 (2.83x); both are run.
- All cells, 77 TFs. Fold change = (knockdown CP10k + 0.1) / (control CP10k + 0.1), control weighted by lane (m83). Rules: |z| >= 2 (now), 2.5, 3, 4, 5; 1.25x, 1.5x, 2x, 2.83x; |z| >= 2 with 1.5x, and with 2.83x; the 100, 200, 500 genes with the largest |z| per TF.
- Benchmark: targets, median and range per TF, TFs with 50 / 20 targets; chance = same numbers of control cells drawn per lane, 10 draws, same rule (not defined for the top-N rules); repeat = passes the rule in both cell halves with the same sign in at least 10 of 20 splits (m85), control cells split too; also without the five TFs with the most targets. Halves hold half the cells, so a fixed z cutoff is harder to pass there.
- Expression: median control CP10k of the targets, and the share under 0.1 CP10k, because a fold change with a small pseudocount can favour lowly expressed genes.
- Models: old ABC, Binding-BC, denoised ATAC-BC at the top 1,000 genes and at the top 10 % of each TF's own list; precision, recall, real / random, swap ratio (10,000 permutations). 69 TFs, and the 26 with the most targets at |z| >= 2. 14 rules are compared, p values are not corrected. The rule will not be chosen by the model scores alone; chance and repeat come first.

## ChIP-seq ABC per TF (m84_chip_abc_per_tf.py, 2026-12-15)
Lists of m85 amendment 2 (19 TFs, hg38): ChIP-seq ABC = peak strength of the ChIP peaks as activity for all 19 (variants a3 and b). Per TF precision and recall beside Binding-BC and old ABC, one vertical figure. Pooled, random and swap numbers for all 19, without CTCF, and for the TFs with at least 25 % of their ChIP peaks in HEK293T ATAC peaks (11 TFs, peaks of all files of a TF together). That last split was chosen after the 19-TF result and the genome version check, so it is exploratory. Also the two read-based variants for the six TFs with reads.

## Candidate list rule: top 10 % of each TF's linked genes (m84_candidate_top10.py, 2026-12-15)
For the owner to look at before choosing a rule; the rule stays top 1,000 genes and |z| >= 2. Own binding, old ABC and denoised ATAC-BC; list = the top 10 % of a TF's linked, tested genes by summed ABC share. Per-TF precision and recall on targets |z| >= 2 and |z| >= 3, 69 TFs in the order of the existing plots, x axes equal across the models. At |z| >= 3 TFs with fewer than 50 targets are drawn lighter. Pooled: top 1,000, top 25 %, top 10 % by |z| >= 2, 2.5, 3. These cells were seen in earlier sweeps of the same day, so this is a display and not a new test.

## Stage 1 benchmark at |z| >= 2.5 (m84_stage1_z2p5.py, 2026-12-15)
Owner's decision, 2026-12-15: the Stage 1 target rule is now |z| >= 2.5 on the all-cell knockdowns (20,776 targets, 77 TFs, same development and test TFs). Link rule unchanged: top 1,000 genes per TF. Stage 2 on hold. The |z| >= 2 files stay.
- Per-TF precision and recall of old ABC, own binding, denoised ATAC-BC (69 TFs, TF order of the |z| >= 2 figures, equal x axes, lighter bars under 50 targets); target counts; ChIP-seq ABC, 19 TFs, peak signal.
- Tables: caps 250 to none, top 25 / 10 / 5 % per TF; hits over random; own over swapped TFs (10,000 permutations) for top 1,000 and the percentile cuts; the 26 TFs with the most targets at |z| >= 2, kept the same; ChIP pooled with and without CTCF.
- Benchmark: targets, control-cell count, share repeating in half splits. Candidate list cuts (top 25 and 10 %) drawn for a decision on the list rule; the cut is not chosen here.
The rule was chosen after 14 target rules had been compared, so p values are descriptive.

## Fold change distribution (m84_fold_change_noise.py, m84_fold_change.py, 2026-12-15)
Question (owner): is the fold change distribution so wide that random genes look like the linked ones? Diagnostic, no rule changes.
- Fold change per TF and gene = (knockdown CP10k + 0.1) / (control CP10k + 0.1), all cells, log2, 77 TFs, tested genes without the TF's own gene.
- Linked = own binding, top 1,000. Random = not-linked tested genes of the same TF: all of them for the curves, 1,000 draws of equal size for the ranges; a second set of draws with the same expression (20 bins of control CP10k) as a side line, because linked genes may be expressed higher.
- Control cells only = the 10 draws of control cells with each TF's cell numbers, against the other controls.
- Mean, SD, percentiles, shares beyond 1.25x, 1.5x, 2x; also for control CP10k >= 1 and < 1, per TF, and for the 26 TFs with the most targets at |z| >= 2.

## Fold change boxes (m84_fold_change_boxes.py, 2026-12-15)
Owner's request: one box = fold change after knockdown of a TF's linked genes, next to it the same number of random genes; CV = SD / mean of the fold changes in each set.
- Linked = own binding, top 1,000, own knockdown, all cells. Random = not-linked tested genes of the same TF; the first of 1,000 draws is drawn, all 1,000 give the range. Side line: random genes with the same expression (20 bins of control CP10k); genes with control CP10k >= 1.
- Figures: pooled, per TF (69, same order), per-TF CV. A TF counts as wider when its CV lies above the 97.5 % point of its draws.
List rule stays top 1,000 genes per TF (owner skipped the change).

## P values from control cells (m84_p_draws.py, m84_p_values.py, 2026-12-15)
Owner's question: can the knockdowns give p values? The data mark no replicate screens; cells are the only units, so p values speak about cell-to-cell noise, not about a repeated experiment. Diagnostic; the benchmark stays |z| >= 2.5.
- 1,000 draws of control cells with each TF's cell numbers and lanes against the other controls, same z. p per gene = (1 + draws with |z| at or above the real |z|) / 1,001. With 11,000 genes the smallest p (0.001) limits what FDR can pass per TF, so a second p pools the draws over genes of similar expression (10 groups) within the TF. Benjamini-Hochberg per TF, 5 / 10 / 20 %.
- Expected false share of the |z| >= 2 / 2.5 / 3 lists = mean count in the control draws / real count.
- Guide pairs: the benchmark averages z over guide pairs (9 TFs with two or three), which should narrow z; the SD of z in the control draws shows by how much, and "calibrated z" divides by it.
- Cross-check: rank-sum test over cells, all controls; the same test on control cells posing as a knockdown shows its false calls. No count model: about 2 cells per TF and lane, lanes are not replicates.
- Guide agreement for TFs with more than one pair. Stage 1 (three models, top 1,000, 69 TFs) on FDR 10 %, calibrated |z| >= 2.5 and rank sum FDR 10 %.

## Guide pairs pooled (m84_guide_pooling.py, 2026-12-15)
The 9 TFs with fewer than 50 targets at |z| >= 2.5 are the 9 with more than one guide unit (E2F3, HOXB6, HOXB8, HOXD10, SOX4, STAG2, ZBTB7A, ZNF768: two promoters; HP1: CBX1, CBX3, CBX5). tfmat averages the z of the units; the average of k independent z has an SD of 1 / sqrt(k), so a fixed cutoff is stricter for them.
- For these TFs: z averaged (now), all cells pooled (the formula of a one-pair TF), each pair alone; targets at |z| >= 2 / 2.5 / 3, the same from 200 control draws built the same way, correlation between pairs, own-gene knockdown. One-pair TFs for comparison. Pooling takes every cell of the TF, also from units under 25 cells.
- The averaging counts as the cause if the control-draw SD is near 1 / sqrt(k) when averaged and near 1 when pooled.
- Corrected matrix in a new file; the benchmark file is not changed; three models on both. The p value draws use the pooled z.

## Hub browser, one row per TF (m84_hub_per_tf.py, 2026-12-15)
Owner's request: the chr19 hub window without Hi-C map, loops and binding tracks; one row per top TF with its coordinated-binding edges, its ABC links and the knockdown fold change of each gene.
- Top TFs: the 6 with the most Hi-C supported edges in the hub (ties: more edges with an ABC link of the same TF). Edge red = ABC link of the same TF along it, 5 kb rule. Links: all own-binding links with element and gene start in the window; darker = gene in the TF's top 1,000.
- Bars at the gene start: log2 fold change, all cells, tested genes only, same scale in every row; full colour at |z| >= 2.5 (current benchmark z). Figure 3 files are only read.

## Single knockdowns (m84_single_kd.py, m84_single_kd_plot.py, 2026-12-15)
Owner's request: take single perturbed genes and see how the other genes respond.
- E4F1, NRF1, NME2, CTCF (many targets), MAZ, EZH2, RBBP4 (middle), ZNF768 (few). Cells of all guide pairs of a target pooled, against all controls.
- References outside the panel: only 9 other targets of the screen are on disk (cohesin genes of m26); the full screen would need a large download. Taken: the 4 with at least 150 cells and the largest SD of log2 fold change over control draws.
- Per target: other genes, linked genes (top 1,000), 10 control draws with the same cell numbers and lanes; SD, genes beyond 1.25x, |z| >= 2.5 and 4, largest changes at control CP10k >= 1.

## ChIP-seq positive control, boxes (m84_chip_boxes.py, 2026-12-15)
Owner's request: the linked and random boxes again with ChIP-seq as positive control. 19 TFs with HEK293 / HEK293T ChIP-seq (hg38 files), |fold change| definitions as in "Fold change boxes".
- Lists: ChIP-seq ABC, own binding, old ABC (top 1,000 each). Stricter: genes with a ChIP-seq summit within 1 kb of the gene start, top 200 by signal (signal / sample median, mean over samples); its random genes have no such peak.
- Random: same number of tested genes outside the list, 1,000 draws, plain and with the same control expression (20 bins). CV, percentiles and share with |z| >= 2.5, pooled and per TF.

## Random genes with the same expression, all models (m84_expression_matched.py, 2026-12-15)
Why: own-binding top 1,000 genes had 1.09x the targets of plain random genes, but not more than random genes with the same control expression.
- Every Stage 1 list (69 TFs: top 1,000, 25, 10, 5 %; 26 TFs: top 1,000, 10 %; 19 / 18 / 11 ChIP-seq TFs: top 1,000), targets |z| >= 2.5 and >= 2. Random = tested genes outside the list, 1,000 draws, plain and matched in 20 bins of control CP10k within the TF. Reported: hits, ratio to the mean of the draws with the range from the 2.5 and 97.5 % draws.
- Own against swapped lists (10,000 permutations): also with hits divided by the number expected from the expression bins of the knocked-down TF.
- Added as a sheet to stage1_z2p5.xlsx; nothing else in it changes.

## Corrected matrix from here on (2026-12-15)
The 9 TFs with several guide pairs had their z averaged over pairs, which makes a fixed cutoff stricter. Single knockdowns, ChIP-seq boxes, hub browser, expression-matched random and p values use out/guide_pooling/benchmark_all_cells_guides_pooled.npz (cells pooled; 22,304 targets at |z| >= 2.5) and pooled_fold_changes.npz (same for fold change, written by m84_single_kd.py). The old matrix is kept; plots already made are not redone.

## More spread measures (m84_spread.py, 2026-12-15)
- Beside the CV: SD and median absolute deviation of log2 fold change, and mean |z|. Every set against 1,000 random draws with the same control expression (20 bins; the default comparison from now on) and against plain random draws. Corrected matrix.
- Sets: own binding, old ABC, denoised (top 1,000 and top 10 %; 69 TFs and the 26 with most targets); ChIP-seq ABC, own binding, old ABC on the 19 ChIP-seq TFs; ChIP-seq promoter peaks, top 200.

## Promoter test with our own peaks (m84_own_promoter.py, 2026-12-15)
Question: ChIP-seq peaks at promoters mark genes that respond (about 2x). Do our own peaks of the TF do the same?
- Set per TF: genes with one of our peaks (q <= 0.05, as used by own binding) whose summit is within 1 kb of the gene start; top 200 by own reads in the summit +/- 250 bp. Checks: top 100, top 500, and top 200 by peak signal. ChIP-seq promoter sets by the same rule.
- Share responding at |z| >= 2.5 and at FDR 10 % (control draws, pooled), against 1,000 draws of random genes without such a peak, same expression (default) and plain. Own against swapped lists as in the last section.
- TF groups: 69, 26, 19 with ChIP-seq, the 10 with 50 or more FDR targets, the 5 in both. Own binding and old ABC top 1,000 in the same table.

### Hub browser, second version (2026-12-15)
Links and bars were at the same gene start, but the element end of a link looked like a target without a bar. Now: links stand on the gene line, fold change bars directly below it; gene end = the gene start used for the bar, dot and guide for genes in the top 1,000, black outline on their bars, open bars for genes without a link; link of a gene's own promoter = short tick; links only to tested genes; names under each row; one line with all tested gene starts above the gene models.

## Gene start against the main transcript (m84_gene_start.py, 2026-12-15)
The ABC models use one start per gene (GENCODE 46 gene record). Compared, strand aware, with the MANE Select start in GENCODE 50 (Ensembl canonical where a gene has none): share of genes off by more than 0.5, 1, 5, 20 kb, direction, all ABC genes and tested genes. Then share of such genes in the own-binding top 1,000 lists (69 TFs) and recall / precision at |z| >= 2.5 for genes off by > 1 kb and genes within 500 bp. No links are rebuilt.

## Promoter test with the main transcript start (m84_own_promoter_mane.py, 2026-12-15)
The promoter test with our own peaks, with the MANE Select start of GENCODE 50 (Ensembl canonical where a gene has none; genes without either left out). All else the same: peak within 1 kb, top 200, corrected matrix, 1,000 matched random draws. Reported next to the first version.

## Cell choice, side test (m84_cell_choice.py, m84_cell_choice_lists.py, 2026-12-15, written before any number)
Question: does another choice of knockdown cells give a cleaner screen? The benchmark (all cells, corrected matrix) is not changed by this.
Versions, cells of a TF pooled, |z| >= 2.5: (a) all cells, all controls; (b) all cells, controls matched on sgRNA UMI (20 strata per lane, as m78); (c) cells in the upper half of their lane by sgRNA UMI / total UMI, controls cut the same way; (d) cells with own-gene expression zero or below the control median, controls by the same rule for the same gene; (e) responder call in the style of mixscape: signature of genes with |z| >= 2.5 from one half of the cells, two-normal mixture on the other half (control part fixed), halves swapped, responders against all controls. For c and d also as many randomly chosen cells from a.
Each version against 20 draws of control cells with the same lanes and number, put through the same choice (for e the whole responder call on fake knockdowns; share of fake responders given).
Measures: targets, real and control; share of targets that repeat with the same sign in the other half of the cells (controls halved too, 10 splits), same TF and other TF; rank correlation of the halves, same TF and other TF; hits of Binding-BC, old ABC (26 and 69 TFs) and ChIP-seq ABC (19 TFs) top 1,000 against random genes with the same expression.
The 26 strong TFs were picked by their targets in version a, which favours a; the 77 TFs are given beside them. Better means: more targets over control AND more repeats than as many random cells, not more targets alone.

## Own signal at the promoters (m84_promoter_signal.py, 2026-12-15, written before any number)
Main transcript start, corrected matrix, |z| >= 2.5, 1,000 random sets of the same expression. Links unchanged; the rankings are for this check only.
A, 19 TFs with ChIP-seq: at the ChIP-seq top 200 promoter genes, the share with one of our peaks within 1 kb and the median percentile of our reads within 1 kb, against genes of the same expression without a ChIP-seq peak there; the same for the responding and the other genes; the share of our top 200 with a ChIP-seq peak; Spearman of our reads with the ChIP-seq signal, with the reads of the other 78 TFs, and of ours with ChIP-seq given the other TFs.
B: genes with 5 or more own reads ranked by (own CPM + 1) / (background CPM + 1). B1: background = reads of the other 78 TFs pooled; B2: ATAC. Top 200, 100, 500; 19, 69, 26 TFs and the 10 FDR TFs (also FDR 10 % targets); own over swapped TF; genes shared with the ChIP-seq top 200 and by chance. Beside them: plain read count, our peaks, ChIP-seq. Check on noise: 20 or more own reads. Random genes are all other tested genes of the same expression. Two new rankings at 4 TF groups: a ratio just above 1 in one of them is not a finding.

Addition after the first numbers (B above random for the 10 FDR TFs, NRF1 far above its own random genes): the same with each of the 10 TFs left out, and the 26 and 69 TFs without NRF1 (m84_promoter_signal_loo.py).

## Boxes: ChIP-seq, ours, random (m84_boxes_chip_ours_random.py, 2026-12-16, written before any number)
Asked by Yuyang: boxes with ChIP-seq, our data and random genes side by side. The 19 TFs with ChIP-seq, one row per TF, all TFs pooled on top. Figure 1: top 1,000 link lists (ChIP-seq ABC, Binding-BC). Figure 2: top 200 genes with a promoter peak (main transcript start). Fold change (knockdown CP10k + 0.1) / (control CP10k + 0.1), all cells pooled, own gene out. Random: as many genes as our list, same expression bins, in neither list; one fixed draw for the box, 1,000 draws for the ranges. Where we have no list (SETDB1 promoter peaks) the random genes match the ChIP-seq list and stay out of the pooled row. Table also: plain random, and random matched to the ChIP-seq list. Box quartiles, whiskers 5 and 95 %; fewer than 10 genes shown as dots.

Change, 2026-12-16 (Yuyang): promoter-peak boxes and their table removed from this figure set; link lists only.

Change, 2026-12-16 (Yuyang): the random box is plain random (as many tested genes as our list, in neither list, any expression); random genes of the same expression stay in the table.

Change, 2026-12-16 (Yuyang): TFs along the x axis, CV of each box on top. Numbers unchanged.

## Boxes: all genes per knocked-down TF (m84_boxes_all_genes.py, 2026-12-16)
Asked by Yuyang: the usual spread of the Perturb-seq data. Fold change of every tested gene (own gene out), one box per TF, 77 TFs, widest CV first, all pooled on the left; CV on top. Same measure, whiskers and matrix as the side by side boxes.

Addition before any number was read: a box of control cells posing as knockdowns (same lanes and cell number, one draw pooled over TFs) beside the pooled box, and per TF the CV of 20 such control draws (m84_control_fold_changes.py).

## Hub browser, change 2026-12-16 (Yuyang): ABC links matched to the edges highlighted
Edge and link of the same TF are paired by the rule of the 36 % (one end within 5 kb of the gene start, the linked element on the other end, all Binding-BC links) and share one red; every other link faded, no top 1,000 emphasis. New first row with all 50 edges. Must reproduce 18 of 50 matched edges. Rows ordered by matched edges.

## Boxes with sgRNA dose (m84_dose_fit.py, m84_dose_boxes.py, 2026-12-16, written before any number)
Asked by Yuyang after Santinha et al. 2023 (Nature): knockdown strength as a continuous value, sgRNA expression as its proxy. Both box plots again with a dose fold change; binary versions stay; the benchmark (|z| >= 2.5, all cells) is not changed.
Dose d = log((sgRNA UMI of the cell + 1) / total UMI), both sgRNAs of a pair added, minus the median of the control cells of the same lane.
Own-gene check, 77 TFs: Spearman of d with the own gene (CP10k over control), Poisson slope of the own gene on d (offset total UMI, quasi-Poisson p), its slope in control cells, own gene left in the lowest and highest third of d. If it does not fall with d for most TFs, say so.
Model per TF and gene: Poisson, offset log total UMI, terms knockdown K, d, K x d. It separates into one fit for knockdown and one for control cells, solved exactly from sums, so all control cells of the same lanes are used (lane weights as in the knockdown) and no sample of 20,000 is needed. Quasi-Poisson dispersion per gene from all cells.
Readouts: (a) fitted knockdown over fitted control CP10k, both + 0.1, at the 90 % point of d of that TF's cells; (b) z of K x d; (c) the binary fold change as before. Noise: 20 draws of control cells posing as each knockdown (same lanes, same number, own d), same fit.
Compared: ChIP-seq, ours, plain random (same draws as the binary plot), 19 TFs and the 10 FDR TFs: CV, share beyond 1.25x, share with |z| of K x d >= 2.5. Better means further outside the random range than the binary version, not a wider box.

Change, 2026-12-16 (Yuyang): matched ABC links blue, edges red, all other links grey and visible, also in the first row.

## The 10 usable TFs, one by one (m84_ten_tfs.py, 2026-12-16, written before any number)
Asked by Yuyang: how do we perform on the 10 TFs with 50 or more FDR 10 % targets? Top 1,000 lists of the three models and the ChIP-seq links (5 of the 10), hits at |z| >= 2.5 and FDR 10 %, against random genes of the same expression (default) and plain, per TF, pooled, and pooled without NRF1; own against swapped lists.

## CV on the 10 usable TFs (m84_ten_tfs_cv.py, 2026-12-16, written before any number)
Asked by Yuyang. CV (SD / mean, ddof 1) of the fold changes of our top 1,000 and, for the 5 TFs with ChIP-seq, the ChIP-seq links, against 1,000 plain and 1,000 expression-matched random sets of the same size, per TF and pooled. Hits of ChIP-seq against ours directly: Fisher test on the 4 TFs where both lists have 1,000 genes.

## Perturb-seq workbook (m84_export_meta.py, m84_export.py, 2026-12-16)
Asked by Yuyang: the knockdown data as one Excel file. 77 TFs by tested genes, corrected all-cell matrix: fold change (both orientations), log2 fold change, z, FDR, knockdown and control CP10k, per-TF table, notes. Own gene blank in its own column. Export only, no new numbers.

## Binding x histone marks (m84_histone_build.py, m84_histone_eval.py, 2026-12-16, written before any number)
Asked by Yuyang after a question of his PI: multiply the binding data by H3K27ac and by H3K27me3, so that repressive TFs are not missed. Comparison only; benchmark, Binding-BC links and delivered plots stay.
- Same as Binding-BC in all versions: elements (the TF's q <= 0.05 peaks and all promoters), Hi-C contact, genes and gene starts, share = activity x contact over the sum for the gene, links with share >= 0.02 and >= 5 own reads, top 1,000 genes per TF by summed share (ties by own reads, then random).
- Activity: Binding-BC = own reads per million. Binding x H3K27ac = sqrt(own x H3K27ac). Binding x H3K27me3 = sqrt(own x H3K27me3). Binding x both marks = sqrt(own x (H3K27ac + f x H3K27me3)), f sets the H3K27me3 total over the union of all TFs' elements equal to the H3K27ac total. Marks = reads overlapping the element, per million; no pseudocount, zero reads give activity 0. Reported: elements and Binding-BC links lost for that reason, peaks with any H3K27me3 read.
- H3K27ac: SRX18002015/16 as in the ABC. H3K27me3: none on Longleaf; planned GSE293622 (HEK293T wild type, 2 replicates with inputs), same processing. Needs the owner's yes; the H3K27ac version runs first.
- m81 already had sqrt(own x H3K27ac) (A-ownK27) among its 6 versions, tested at |z| >= 2 with another list size; this run repeats it under the present rules.
- Tests: |z| >= 2.5, corrected matrix: pairs, hits, precision, recall; plain and expression-matched random genes, 1,000 draws. All TFs with a list, and the 10 TFs on FDR 10 % targets. Genes shared with the Binding-BC list. "Better than Binding-BC" only if the ratio over matched random genes is above 1 beyond the 95 % range AND the hits minus those of Binding-BC are above 0 in a resampling of TFs (2,000, 95 % interval). Three versions are tried, p values are not corrected.
- Repressive TFs: EZH2, MTF2, PCGF6, RBBP4, RBBP7, SETDB1, HP1, those with a knockdown: linked responding genes going up and down, the same for random genes and for all tested genes, per TF and pooled.
- ChromHMM class of the elements behind the top 1,000 links (state with the largest overlap): promoter, bivalent, enhancer, Polycomb, heterochromatin (Het, ZNF/Rpts), other.

## Fact checks: ChIP-seq links against ours (m84_chip_facts_build.py, m84_chip_facts.py, 2026-12-16, written before any number)
Asked by Yuyang: how many ChIP-seq peaks go in and how many genes come out, next to ours, and why ChIP-seq and our data look so alike. 19 ChIP TFs; ChIP lists a3 / b of m85 (hg38_fix), ours = Binding-BC top 1,000. Both lists are rebuilt and must equal the saved ones. Counts only, no new rule.
- Per TF and source: peaks in the file (unique intervals; every sample and the sum), cell type, reads; elements after adding all promoters, split into with a peak and promoter only; elements with a kept link, same split; links, linked genes without cap; genes in the top 1,000; peaks overlapping a peak of the other source (>= 1 bp), both ways, and the same against the other 18 TFs.
- (1) Genes shared by the two top 1,000 lists of the same TF; median shared with our lists of the other TFs and with the other ChIP lists; expected for random draws from the tested genes, plain and with the same control expression (20 bins; 1,000 draws for the range).
- (2) List genes by the element with the largest share: peak within 1 kb of the gene's start, promoter without a peak (activity 0 in the ChIP lists, so never linked there; own reads in ours), distal peak. Per class hits at |z| >= 2.5 against random genes of the same expression (1,000 draws, genes not on the list).
- (3) The 200 genes with the strongest ChIP peak at the promoter (chip_promoter_sets.npz): how many are linked at all, in the top 1,000, and at which ranks; hits by list rank 1-200, 201-500, 501-1,000, both sources, against random genes of the same expression. Ranks come from the summed share, ties by element activity.
- (4) Median percentile of control CP10k among the tested genes, per list.
- Also: number of list genes with a summed share of 1 and of kept elements per gene.

## Boxes: control cells instead of random genes (m84_control_z.py, m84_boxes_control_cells.py, 2026-12-16, written before any number)
Asked by Yuyang: the control group should be cells with a non-targeting sgRNA, in equal number, not random genes. Control cells posing as each knockdown: as many cells as the knockdown, same lanes, left out of the reference, 20 draws, seed 20262100 (the draws of control_fold_changes.npz, must be identical; z is now kept per gene). Same gene lists as before, 19 ChIP TFs.
- Four boxes per TF: ChIP-seq links and our links, each in the knockdown and in control cells; whiskers 5-95 %, CV on top. The plot shows draw 1 of 20, the table all draws (median, lowest, highest).
- Added by us, marked as such: share of genes with |z| >= 2.5, knockdown against control cells, per list, pooled over the 19 TFs and over the TFs with 50 or more FDR 10 % targets; the same for all tested genes. Second sheet: all 77 TFs with our list.
The plain random version stays.

## Side test: ranking by binding strength (m84_strength_build.py, m84_strength_eval.py, 2026-12-16, written before any number)
Follows the fact checks: the summed share does not measure strength, and lists of TFs with few peaks fill up with far links. Side test only, current lists and files stay.
- Gene score = sum of activity x Hi-C contact over the elements within D of the gene start (element midpoint), not divided by the total of the gene and without the 0.02 share cut. Elements, activity (ChIP-seq: peak signal, ours: own reads per million, 5 or more reads), contact, gene starts and the rule for other genes' promoters as in the current links. D = 100 kb (main), 20 kb, no limit (5 Mb). Reference: strongest element with a peak within 1 kb of the start, promoter only. Top 1,000 genes per TF, ties at random (fixed seed); genes tied at the cut are counted, also for the current rule on all 77 TFs.
- Evaluation as in the fact checks, |z| >= 2.5: share of changed genes in the knockdown and in control cells posing as it (20 draws), ratio over random genes of the same expression (1,000 draws), own against swapped lists; genes shared by the ChIP-seq and our list of the same TF against other TFs and chance; how many of the 200 strongest ChIP-seq promoter peak genes enter. 19 ChIP TFs for both sources, then our lists on all TFs, and on the 10 TFs with 50 or more FDR 10 % targets with those targets.
- "Better than the current ranking" only if the ratio over random genes is above 1 beyond the 95 % range and the gain in that ratio over the current lists is above 0 in a resampling of TFs (2,000, 95 % interval). Four rankings are tried, p values are not corrected; D = 100 kb is the one that counts.

## Side test: ChIP-seq at our read depth (m84_depth_build.py, m84_depth_eval.py, 2026-12-16, written before any number)
Question: do our links fail because our data has few reads? The 6 TFs with ChIP-seq reads on Longleaf: CTCF, MAZ, ZBTB7A, ZIC2, ZNF777 (HEK293), ZNF282 (HEK293T ChIP-exo). Score = strength within 100 kb, top 1,000 genes, same contact, starts and 5-read floor as our lists; activity = reads (5' ends, MAPQ >= 10, no duplicates) per million.
- (a) ChIP-seq reads drawn at random down to our read number for the TF, full-depth ChIP-seq peaks. (b) the same reads, peaks called from them with our rule (MACS2 -p 0.01 --nomodel --shift -75 --extsize 150 --keep-dup all --call-summits, no control, then q <= 0.05). (c) all reads, ChIP-seq peaks. (d, added) all reads, peaks called with our rule, to tell depth from peak calling. (a) and (b): 5 draws, seeds 20262800 + draw. Beside them the peak-signal list of the strength side test and our own list.
- Per TF: reads, peaks, usable elements, genes, hits at |z| >= 2.5 (CTCF also FDR 10 %, the only one of the 6 among the 10 usable TFs) over random genes of the same expression (1,000 draws), the same genes in control cells (20 draws), genes shared with (c). Pooled over the 6 TFs per draw; median and range over draws.
- The signal counts as surviving our depth if the pooled ratio of the median draw is above 1 beyond the 95 % range of the random genes. Says nothing about the 13 TFs without reads.

## Options for the gene list rule (m84_rule_options_build.py, m84_rule_options.py, 2026-12-16, written before any number)
Yuyang (2026-12-17 00:52Z): "let's not use top genes then". Comparison for the choice, nothing is replaced. ChIP-seq on the 19 ChIP TFs; ours on the same 19, on all TFs with a list, and on the 10 usable TFs (FDR 10 % targets there, |z| >= 2.5 elsewhere).
- (a) current rule, top 1,000 by summed share. (b) strength within 100 kb, top 200, 500, 1,000, 2,000. (c) strength cutoff without a fixed number: one value per data type (ChIP-seq from 19 TFs, ours from all 77), set so that the median TF keeps 500, 1,000 or 2,000 genes; left out where the median TF has too few scored genes. (d) no cut: all genes with a link of share >= 0.02, and all genes with a strength score above 0.
- Per rule: genes, median, smallest and largest list, TFs under 50 and over 5,000 genes, hits, precision, recall, ratio over random genes, plain and of the same expression (1,000 draws, 95 % range), share of the genes changed in control cells posing as the knockdown (20 draws), own over swapped lists (10,000 permutations, same expression).
- Random genes are drawn from all tested genes of the TF, list genes included, because uncut lists leave too few others. This pulls the ratios towards 1 for long lists, also against the earlier tables (genes not on the list).
- Cutoffs are set by list size only, not by hits. The rule with the best number here is picked among about ten on the same benchmark, so its value is optimistic.

## Stage 1 under two list rules (m84_rules_ac_build.py, m84_rules_ac.py, 2026-12-16, written before the numbers below; the pooled rule table was already seen)
Yuyang (2026-12-17 00:56Z) picked two of the three options: rank by strength and keep 1,000 (A), and all linked genes without a cut (C). New files only, the top 1,000 by share lists stay.
- A: activity (own reads per million) x Hi-C contact, summed over the elements within 100 kb of the gene start, not divided by the total of the gene; top 1,000 genes per TF, shorter where fewer genes have a score. Elements, 5-read floor, contact and starts as in the current links. C: every gene with a link of share >= 0.02; out/own_top1000/links.tsv.gz is already cut to 1,000 genes, so the uncut links are taken. ChIP-seq on the 19 ChIP TFs under both rules.
- Lists: TF, gene, score, rank, strongest element (largest contribution) and its distance.
- Benchmark |z| >= 2.5, corrected all-cell matrix (the figures of 2026-12-15 used the older one for 9 TFs, so the old rule is scored again). Per TF: list size, hits, precision, recall, random genes plain and of the same expression (1,000 draws from all tested genes, the same reference for both rules), control cells posing as the knockdown (20 draws). Pooled: all TFs, the 10 broad TFs, the others, the 10 usable TFs (FDR 10 %), ChIP TFs; own over swapped lists.
- Figures, PNG: per rule targets, linked genes, precision and recall per TF, TFs ordered by number of targets, lighter bars for lists under 50 genes; per rule ChIP-seq next to ours; one comparison of the old rule, A and C (ratio over random genes of the same expression).

## Histone marks under the strength rule (m84_histone_strength_build.py, m84_histone_strength.py, 2026-12-16, written before any number)
The top 1,000 by share rule was dropped (Yuyang, 2026-12-17 00:52Z), so the versions of "Binding x histone marks" are scored under rule A as well. Comparison only.
- Same elements, 5-read floor, contact, starts and 100 kb limit as rule A; only the activity changes: own reads per million, sqrt(own x H3K27ac), sqrt(own x H3K27me3), sqrt(own x (H3K27ac + f x H3K27me3)), f as in m84_histone_build.py. Top 1,000 genes per TF. The Binding-BC lists must equal rule A.
- Per version: hits, precision, recall, random genes of the same expression from all tested genes (1,000 draws), control cells, own over swapped; all TFs, 10 broad, others, 10 usable (FDR 10 % and |z| >= 2.5), the 7 repressive TFs with genes going up and down apart.
- "Better than Binding-BC": the ratio over random genes is above 1 beyond the 95 % range AND the precision minus that of Binding-BC is above 0 in a resampling of TFs (2,000, 95 % interval), on all TFs. Groups are side results. Three versions are tried, not corrected.
- A first run with H3K27ac only, before H3K27me3 is aligned, checks the code; the rule above does not change after it.

## Why the all links lists are long (m84_why_long.py, 2026-12-16, written before any number)
Yuyang (2026-12-17 03:55Z): "this is too much I guess, why??". Description only, no new list and no knockdown score. Per TF under rule C: links per gene, genes linked through a called peak of the TF and genes linked only through promoters without a peak, own promoter, reads of the strongest element, strongest element beyond 100 kb. ChIP-seq from its gene list table.

## Side test: what makes the all links lists long (m84_why_links_build.py, m84_why_links.py, 2026-12-16, written before any number below; the counts of m84_why_long.py were already seen)
Yuyang (2026-12-17 03:55Z): "this is too much I guess, why??". Nothing is replaced.
- Class of every gene of rule C by its link with the largest share: own promoter (element edge within 1 kb of the start) with a peak, own promoter without a peak, distal by distance of the element centre: within 20 kb, 20 to 100 kb, 100 kb to 1 Mb, beyond 1 Mb. Genes with links beyond 100 kb only, usable elements, links, genes per element, elements per gene, genes with one dominant element (share 1, above 0.5). Ours per TF and pooled; ChIP-seq (19 TFs) the same.
- Settings: share 0.02 (now), 0.1, 0.2, 0.5; distance none (now), 1 Mb, 100 kb, 20 kb; elements peaks and promoters (now) or peaks only (promoters without a peak leave the sum as well); reads 5 (now), 10, 20. One at a time and all 96 combinations. Distance and read limits remove links, the sum for the gene stays.
- Per setting: list sizes (smallest, median, largest TF, the 10 broad, the 10 usable), hits over random genes of the same expression from all tested genes (1,000 draws, 95 % range), all TFs at |z| >= 2.5 and the 10 usable TFs at FDR 10 %. One-change settings also with control cells and swapped lists.
- 96 settings on one benchmark: the best one is optimistic and is not a result. A setting "moves the benchmark" only if its range is above 1 in both groups. The setting 0.02, none, peaks and promoters, 5 must equal rule C.

## Choosing the link cutoffs on the ChIP-seq control (m84_link_grid_chip.py, m84_link_grid.py, 2026-12-16, written before any number of the settings was looked at)
Yuyang (2026-12-17 03:57Z) wants the links cut down to the actual signal. Nothing is replaced, rule A and rule C stay.
- Grid: share 0.02, 0.1, 0.2, 0.5; distance 5 Mb (now), 1 Mb, 100 kb, 20 kb; reads 5, 10, 20; for ours also peaks only. ChIP-seq has no read floor: per TF the weakest peak elements by signal are removed, the same share as 10 and 20 reads remove from our elements with 5 reads or more (median over TFs with 50 such elements or more). Peaks only does not change ChIP-seq lists, so it cannot be picked there; the present setting stays and peaks only is shown beside it.
- Choice on ChIP-seq only (19 TFs, |z| >= 2.5): highest lower end of the 95 % range of hits over random genes of the same expression, at least 10 of the 19 TFs with 50 genes or more, ties to fewer changes. Check: the 5 usable TFs at FDR 10 %, lower end above 1. Because 48 settings are tried, every ChIP TF is also scored with the setting picked on the other 18.
- The picked setting goes unchanged to our data: all TFs, 10 broad, others, 10 usable (FDR 10 %, |z| >= 2.5), ChIP TFs, TFs without ChIP-seq. Compared with rule A and rule C on the same random genes (all tested genes). "Signal in our data": lower end above 1 on all TFs.
- Also the setting the same rule would pick on our own data (50 genes in at least half of the TFs), labelled as tuned on our result; it is not a result.
- Every cell: list sizes, hits, precision, recall, ratio with range, control cells, own over swapped.

## Our reads at the ChIP-seq sites (m84_chip_sites_build.py, m84_chip_sites.py, 2026-12-16, written before any number)
Question: for the 19 TFs with ChIP-seq, is the weak part where we call sites, or how our reads rank sites? New files only.
- Sites: share of our reads of the TF (5' ends) inside its ChIP-seq peaks (files of the control, merged), against the share of the reads of our other 76 TFs in the same peaks: rank of 77, ratio over their median. Reverse: share of the ChIP-seq peaks with 5 or more own reads, against TFs with at least as many reads taken at the same read number (expected value of the draw); and pair by pair at the smaller read number, TFs with 100,000 reads or more. "Our reads favour the TF's own sites": mean rank position over the 19 TFs above chance, one-sided p < 0.05.
- Lists: elements = ChIP-seq peaks (promoters without a peak get no signal, as for ChIP-seq), activity = our read count. Rule A; rule A with 5 reads or more per site; picked cutoffs (share 0.5, 20 kb) with the same number of sites as the ChIP-seq arm keeps, ranked by reads, ties at random; picked cutoffs with 10 reads or more.
- Arms: ChIP-seq signal; own reads; reads of the 5 of our TFs closest in read number, first those with at least as many, drawn down to the same number, then the nearest below as they are; every site equal (added, rule A only: what the sites give without a ranking); our sites with our reads.
- Scores: hits at |z| >= 2.5 over random genes of the same expression from all tested genes (1,000 draws, 95 % range); 19 TFs, without CTCF, and the 5 usable TFs at FDR 10 %.
- Reading, fixed now: "our reads rank the real sites" if own reads beat the 5 other sets in the exchange test (10,000, one-sided p < 0.05) under rule A on the 19 TFs. "Better sites would help" if own reads at ChIP-seq sites have a range above 1 while our sites do not. An arm with fewer than 10 hits expected or a median list under 50 genes is too few to read.

## Sites called against the other TFs (m84_pool_sites_call.py, m84_pool_sites_build.py, m84_pool_sites.py, 2026-12-16, written before any number)
Question: if the sites of each TF are called against the pooled reads of our other TFs, do the lists get closer to what the ChIP-seq sites give? Side test; the Stage 1 links stay as they are. New files only.
- Calls: MACS2 per TF, own read ends as treatment, read ends of the other 76 TFs as control; -p 0.01, shift -75, extsize 150, all duplicates, summits, then q <= 0.05, as the lab calls. Same calls without control, to separate the control from the re-call.
- Sites, 19 ChIP TFs: share of the sites inside the ChIP-seq peaks of the same TF, against the median over the ChIP-seq peaks of the other 18, and against the sites of the other 18 TFs in the same ChIP-seq peaks; and the share of the ChIP-seq peaks that hold a site. Same for the lab calls and the calls without control.
- Lists: strength within 100 kb, top 1,000, elements with a site only; own reads or every site equal. Same two arms with the lab sites (added), since the current lists also use promoters without a site.
- Scores: hits at |z| >= 2.5 over random genes of the same expression from all tested genes (1,000 draws, 95 % range); all TFs, 10 broad, others, 10 usable at FDR 10 %, 19 ChIP TFs, and only the TFs whose new list has 50 genes or more, all arms on the same TFs. Own over lists exchanged between TFs (10,000). Ratio over the ratio of the current lists, range from drawing TFs 10,000 times.
- Reading, fixed now: "works" = range above 1 and exchange p < 0.05 on all TFs. "Better than now" = ratio over the current lists with a range above 1. An arm with fewer than 10 hits expected or a median list under 50 genes is too few to read.

## Milder link cutoffs (m84_milder_cutoffs.py, 2026-12-17, written before the left-out numbers; the grid itself was already seen)
The setting picked before (share 0.5, 20 kb, 10 reads) keeps only 3 % of the targets on ChIP-seq, because the rule looked at the ratio alone.
- Table: precision, recall and ratio for all 48 ChIP-seq and 96 own settings (read from the grid, not scored again), with all links and strength top 200, 500, 1,000, 2,000. Same random genes for all: same expression, all tested genes.
- Two settings marked on ChIP-seq, 19 TFs, |z| >= 2.5: the most hits among the settings with the lower end of the 95 % range above 1, and above 1.2; ties go to fewer changes. No limit on list size.
- Each ChIP TF scored with the setting picked by the same rule on the other 18. Both settings used unchanged on our data: all TFs, 10 broad, others, 10 usable at FDR 10 %, 19 ChIP TFs, with and without promoters that have no peak.
- A setting with a lower end just above 1 and thousands of genes per TF is not a useful list; it is shown as the outer end of the trade.

## Genes linked by many TFs (m84_common_genes.py, 2026-12-17, written before any number)
Lists: all links, ours (76 TFs with a list) and ChIP-seq (19). Are there genes that sit in the lists of many TFs, and should they be removed?
- Count per tested gene how many TFs link it; same without the 10 broad TFs, and for ChIP-seq. Beside it: the same list lengths filled with random genes.
- Common against rare genes: share that respond (|z| >= 2.5) per TF, linked and not linked; median control CP10k; share of links whose strongest element is at the promoter of the gene.
- Remove the genes linked by more than 90, 75, 50 and 25 % of the TFs (ChIP-seq: of its 19) from the lists, the targets and the random genes alike. Then genes removed, median list, precision, recall (of all targets and of those left), hits over random genes of the same expression (1,000 draws, 95 % range), own over exchanged lists.
- Groups: all TFs, 10 broad, others, 10 usable at FDR 10 %; ChIP-seq 19 TFs, and 5 usable at FDR 10 %.
- Reading, fixed now: removing the common genes helps if the range of the ratio on all TFs is above 1 after removal while it is not before.

## Imputed binding as the binding input (m84_imputed_build.py, m84_imputed.py, 2026-12-17, written before any number)
Binding-BC with the imputed calls of the unified model in place of the raw reads. Promoters, Hi-C contact, link rules and genes as in Binding-BC; no gene is removed.
- Versions: unmasked (unified/work/<tf>/impute/matrix_csr.npz.pre_openmask, main), ATAC_mask (impute/matrix_csr.npz), accessibility_mask (impute_atac_cpm_drop5/matrix_csr.npz). hg38, 1 kb bins x cells, 0/1, raw calls always kept. ZNF768 has no unmasked version and is left out of every pooled comparison, raw and ChIP-seq included.
- Signal: cells with a call in the bin, per million calls of the TF.
- Elements: mappable 1 kb bins (chr1-22, chrX, no ENCODE blacklist) with more cells than the background of the TF (Poisson, mean of the unmasked calls over the mappable bins, Benjamini-Hochberg 5 %) and at least 5 cells, plus the bins that hold a gene start. The cell cutoff is set on the unmasked version and used for the two masked ones, so only the mask differs. Usable for links: at least 5 cells (in place of 5 reads).
- Lists: all links (share >= 0.02 of the gene, the starting point now) and strength top 1,000 (within 100 kb).
- Check: the same code on the raw reads gives back the saved lists of both rules.
- Scores: hits over random genes of the same expression from all tested genes (1,000 draws, 95 % range), precision, recall, list size, own over exchanged lists (10,000), and the ratio over the raw ratio (TFs drawn with replacement). Groups: all TFs, 10 broad, others, 10 usable at FDR 10 %, 19 ChIP TFs, 5 usable with ChIP-seq at FDR 10 %; ChIP-seq on its 19.
- Sites, 19 ChIP TFs: share of the sites inside the ChIP-seq peaks of the same TF, against the median over the ChIP-seq peaks of the other 18 TFs, and against the sites of the other 18 TFs in the same ChIP-seq peaks. Raw lab peaks beside it, as they are and as 1 kb bins; all sites and the top 5,000 of each.
- Reading, fixed now: the imputed input does better than raw if the range of its ratio over the raw ratio is above 1 on all TFs, for the same rule. It carries signal of the TF itself only if the own lists also beat the exchanged lists (p < 0.05). The unmasked version is the main one; the masks are side versions.
- Added before any number: a raw arm in the same form (raw_bins: the raw calls only, unified/work/<tf>/mm, cells with a read per 1 kb bin, same background test on its own mean, 5-cell floor, same link rules). It differs from the imputed versions only by the imputation, so the comparison of the reading rule is made against this arm; the peak-based Binding-BC stays as a second reference.
- Added before any number (the user: all links everywhere for now, same box plots as before). All links is the working rule in every arm; strength top 1,000 stays in the workbook only.
- Box plots (m84_imputed_boxes.py), same boxes as m84_boxes_control_cells.py: fold change of the linked genes in the knockdown beside as many control cells posing as it (same lanes, the same 20 draws, draw 1 in the plot), whiskers 5 to 95 %, CV = SD / mean printed on top. One panel per arm, same TF order in every panel (CV of the ChIP-seq links in the knockdown). Figure 1: ChIP-seq, raw Binding-BC, imputed unmasked, 19 ChIP TFs. Figure 2: raw calls in 1 kb bins, ATAC_mask, accessibility_mask, same TFs. Figure 3: all TFs, raw and imputed unmasked. ZNF768 left out.
- Correction before any score: ZNF768 is one of the 19 ChIP-seq TFs, so every pooled ChIP-seq group has 18 TFs in all arms. The box plots keep its column where a list exists and leave it empty for the imputed versions.
- Reference box changed (the user, 2026-12-17 19:10Z), written before the new boxes are made. Open box = the same number of plain random genes (no expression matching, drawn without replacement from all tested genes of the TF) in control cells: as many non-targeting cells as the knockdown has, same lanes, against the remaining controls. Draw 1 of cells and genes in the plot, 20 draws in the workbook. The linked genes in control cells, the earlier open box, stay as workbook columns only. Filled box, panels and TF order as before; the figures of the first version are replaced. Share of genes with |z| >= 2.5 given for both boxes.
- Same box plots with the top 1,000 (the user, 2026-12-17 19:16Z, "change to top 1000 and generate the same figure"), written before they are made. Lists: strength top 1,000 (activity x Hi-C contact summed within 100 kb), tested genes only, in every arm. Same three figures, two boxes per TF, reference and draws (as many random genes as the list has) and TF order as with all links. `m84_imputed_boxes.py top1000`; new files with strength_top1000 in the name, the all-links files stay.
- Same box plots with the top 2,000 (the user, 2026-12-17 19:26Z, "Change to top 2000"), written before they are made. Lists: the same strength score, 2,000 highest tested genes per TF in every arm (all genes with any signal if fewer), same tie order as the top 1,000. `m84_strength_ranks.py` saves the full ranking per arm and must give back the saved top 1,000 lists of all arms; `m84_top_n.py 2000` scores them (1,000 beside it, same tests as the imputed comparison); `m84_imputed_boxes.py top2000` draws the same three figures. Earlier files stay. The size is chosen by the user after seeing the top 1,000, so 2,000 is not an independent test.

## Direction of the change after knockdown of repressors (m84_direction.py, 2026-12-17, written before any number)
Asked by the user (2026-12-17 19:39Z): how can a repressor be knocked down and the median expression of its linked genes be lower. Check of the box plots, no new lists or cutoffs.
- TF classes: m6 tf_sign_annotation.tsv, high or medium confidence (repressor, activator, dual), the rest "unknown".
- Per TF: knockdown of its own gene; median fold change of the linked genes (ChIP-seq, raw, imputed unmasked; strength top 1,000, top 2,000, all links) in the knockdown; of all tested genes in the same knockdown; of the same linked genes in control cells posing as the knockdown (20 draws, range); of as many random genes of the same expression (20 bins) in the same knockdown (1,000 draws, 95 % range).
- The baseline of a knockdown is the median of all its tested genes, not 1. Linked genes count as shifted up or down only outside the range of the matched random genes.
- Among the genes with |z| >= 2.5: share that goes up, linked against all tested genes of the knockdown. Per class: pooled counts and the mean over TFs of the shift in log2, range from drawing TFs (10,000).
- Why a median can sit off 1 without any effect: median fold change of all tested genes per fifth of control expression, knockdown and control cells.

## Up- and down-regulated genes in separate boxes (m84_up_down_boxes.py, 2026-12-17, written before the figures)
Asked by the user (2026-12-17 20:30Z): "Also do some plots for up-regulation only and down-regulation only boxes". Strength top 2,000, ChIP-seq, raw Binding-BC, imputed unmasked, 19 TFs, same TF order, same two boxes per TF (listed genes in the knockdown; as many random tested genes in non-targeting control cells, draw 1 of 20).
- Fold changes are divided by the median of all tested genes of the same knockdown (of the same control draw for the open box), so 1 is the middle of each experiment.
- Version 1, all genes: up = above 1, down = below 1, the same split in both boxes. CV on top.
- Version 2, responding genes: z >= 2.5 is up, z <= -2.5 is down, the same cutoff in both boxes. Number of genes on top; a box needs 5 genes. The size of the change is set by the cutoff here, so the number of genes is what counts.
- Workbook: both versions, counts in the control cells over 20 draws.
- Changed before any number (the first run, 13582771, stopped on an error): only one version, split at a fold change of 1 as in the earlier plots, no division by the knockdown median, no z version. Up only = fold change above 1, down only = below 1, the same split in both boxes. Three figures per direction, as for the strength top 2,000. One workbook.

## Six repressor TFs, one panel each (m84_six_tfs.py, 2026-12-17, written before the figure)
Asked by the user (2026-12-17 20:50Z): "Get me these six TF's Raw, Imputed, and ChiP box plots", with a picture of EZH2, MTF, HP1, SETDB1, ZNF282, ZNF777. MTF is read as MTF2, the only MTF in the panel. Strength top 2,000, both directions together. Per TF: raw Binding-BC, imputed unmasked, ChIP-seq, each with the listed genes in the knockdown (filled) and as many random tested genes in non-targeting control cells (open, draw 1 of 20). Box style as in the picture: whiskers to 1.5 x IQR, genes beyond as dots. CV and number of genes on top. Fewer than 5 genes: dots only, no box. No list: marked as no data. Workbook with the box numbers and the genes.
- Changed after the first run (13584997, its figure stays on Longleaf and is not delivered): the reference box is now all tested genes of the same knockdown, which is what the user plotted in their own picture, in place of random genes in control cells. Four boxes per TF: all tested genes, ChIP-seq, raw, imputed unmasked. The mean is a cross, as in the picture. Number of genes on top, no CV. Workbook with one sheet per TF (gene, fold change, z, in each list). No tests.
- All links version (user, 2026-12-17 21:04Z: "For this plot use all link"): the same figure and workbook with every linked gene (share >= 0.02, element with >= 5 reads) in place of the strength top 2,000. Argument all_links. The top 2,000 files stay.
- Top 5,000 version (user, 2026-12-17 21:10Z: "Let's do top 5000 instead"): the same figure and workbook with the strength top 5,000 per TF (all genes with any signal if fewer). Argument top5000. Earlier files stay.

## The same boxes for all 19 TFs with ChIP-seq (m84_chip_tfs.py, 2026-12-17, written before the figure)
Asked by the user (2026-12-17 21:22Z): "Can we do exactly the same for all the TFs with ChIP-seq?", with the six-TF picture of the strength top 2,000. Same lists (strength top 2,000, all genes with any signal if fewer), same four boxes (all tested genes, ChIP-seq, raw, imputed unmasked), same look as the picture: white median, mean as a cross, whiskers to 1.5 x box height, every gene beyond as a dot, number of genes under each label, own y axis per TF. 19 panels. Fewer than 5 genes: dots, no box. ZNF768 has no unmasked imputed version. One gene is taken off the axis and marked with an arrow if its fold change minus 1 is more than twice that of the next gene. Workbook with one sheet per TF. No tests.

## Peak cutoff check (m84_peak_cutoffs.py, 2026-12-18, written before any number)
Asked by the user (2026-12-18 16:47Z): "also for the ChIP-seq peaks, check if they follow our standard of p<10^-5 and q<10^-2, also check our binding peaks". A count only, nothing is filtered or rebuilt.
- ChIP-seq: every peak file behind the ChIP-seq ABC of the 19 TFs (m85_abc.py with the hg38 ZNF282 peaks). Per file: source, cell line, caller, peaks, whether narrowPeak columns 8 (-log10 p) and 9 (-log10 q) hold values or -1, the smallest of each, peaks with column 8 above 5, column 9 above 2, and both. Verdict: follows (all peaks pass both), does not, or cannot be checked (a column is missing).
- Ours: the lab MACS2 narrowPeak of each TF: peaks, peaks with q <= 0.05 (the current rule), peaks with p < 1e-5 and q < 1e-2, elements (peaks plus promoters), elements with 5 reads or more, all and those with a peak. Median, range, TFs under 100 peaks on the standard.

## Binding x histone marks, all links, no top-gene cut (m84_binding_histone_build.py, m84_binding_histone.py, 2026-12-18, written before any number)
Asked by the user (2026-12-18 16:47Z): no filtering by top genes; ChIP-seq x H3K27ac and our data x H3K27ac, and the trimethylation for repressors. List = every gene with a link (share >= 0.02).
- Ours: the saved links of m84_histone_build.py (activity sqrt(own x mark), q 0.05 peaks plus promoters, 5 own reads, links to 5 Mb, no pseudocount).
- ChIP-seq: the ChIP-seq ABC of m85 (peaks plus promoters, activity = peak signal scaled to the sample median, an element needs a peak) with activity sqrt(ChIP signal x mark reads per million). The version without a mark must give the saved all-links ChIP-seq lists.
- Marks: H3K27ac SRX18002015/16; H3K27me3 GSE293622. H3K27me3 is computed for all TFs, reported for EZH2, MTF2, PCGF6, RBBP4, RBBP7, SETDB1, HP1 (ChIP-seq: EZH2, PCGF6, SETDB1, HP1).
- Against the knockdowns: |z| >= 2.5, precision, recall, ratio over random tested genes of the same expression (1,000 draws, 95 % range), own over swapped lists. Groups: 19 ChIP TFs, all 77 TFs, repressive TFs.
- Boxes: linked genes in the knockdown, and as many random tested genes in non-targeting control cells (draw 1 of 20), CV on top.

### Added: our peaks at p < 1e-5 and q < 1e-2 (m84_standard_peaks_build.py, 2026-12-18, written before any number of this version)
The user calls p < 1e-5 and q < 1e-2 the standard and wants fewer linked genes; our links use q <= 0.05. Our lists are built once more from the peaks that pass both (narrowPeak column 8 above 5, column 9 above 2). Unchanged: promoters kept as elements, 5 own reads, Hi-C contact, links to 5 Mb, share >= 0.02, all links. Activities: binding only, x H3K27ac, x H3K27me3. The q 0.05 versions stay; both peak rules go side by side in the tables, and the boxes get a row for the standard peaks. The ENCODE ChIP-seq peak sets are not changed. Code check: with the q 0.05 rule the same code must give the saved links.

### Added: the same for the imputed data (m84_imputed_sites.py, m84_imputed_histone_build.py, 2026-12-18, written before any number)
The user on the stricter peaks and the histone marks: "especially for imputed data". Version: imputed, unmasked (unified/work/<tf>/impute/matrix_csr.npz.pre_openmask). ZNF768 has none.
- Now: a site is a mappable 1 kb bin with more cells than the TF's mean per bin (Poisson, Benjamini-Hochberg 5 %) and 5 cells or more. No local background, no separate p and q cutoff.
- Stricter sites: peaks called as the lab called the raw reads. MACS2 callpeak, no control, -f BED -g hs -p 0.01 --nomodel --keep-dup all --call-summits; one 2 bp read at the bin centre per cell with a call in the bin, --shift -500 --extsize 1000, so that a read covers its bin (lab: -75 and 150). Background: the larger of the genome mean and the mean of 10 kb around, as MACS does without a control. Kept: p < 1e-5 and q < 1e-2. Site = the bin that holds the summit, as the raw elements are set on summits; mappable bins only.
- Technical check on CTCF and ADNP before the rest: the summit bin must be the highest bin of its direct neighbours for at least 90 % of the kept summits. If not, the plan is changed here before any list is made.
- Lists: both site rules; elements = sites plus bins with a gene start, 5 cells or more; activity = cells per million, sqrt(x H3K27ac), sqrt(x H3K27me3); all links, share >= 0.02. Binding only with the current sites must give the saved lists.
- Tables: added to the pooled and per-TF sheets, with the share of genes that two TFs' lists have in common (median Jaccard, lists of 50 genes or more). Groups without ZNF768 for the imputed rows. Boxes: one figure per mark for the imputed data.

### Why the ChIP-seq lists stay long (m84_share_check.py, 2026-12-18, written before any number)
The user: "Why is ChIP-seq lists stay that high?" Answer given before this check: the share is relative to the total of the gene, so with few elements per gene nearly every one passes 0.02, and H3K27ac hardly moves the shares. This count tests it. No list is changed; the saved link files hold only the links, not the totals, so the totals are computed again with the same code and must give back the saved lists.
- Versions: ChIP-seq (19 TFs) and ours at q 0.05 (the 19, and all 77), binding only and x H3K27ac. Tested genes only.
- C1: elements with activity above 0 within 5 Mb, per gene: quartiles, % of genes with none, 1 to 49, 50 or more; for ours also the elements with 5 reads or more, and the part of the total held by elements under the floor.
- C2: share of the best element that may link (promoter keep rule and floor): median, % of genes at 0.02, 0.05, 0.1, 0.2, 0.5 or more.
- C3: distance of the best linked element: under 1 kb, 1 to 100 kb, over 100 kb.
- C4: genes linked by binding only and not with H3K27ac: all their linking elements have no H3K27ac read, or the share fell under 0.02.
- C5: per ChIP TF: peaks, elements with a link, linked genes, median elements per gene.
- Support for the answer: long lists at few elements per gene, with best shares far above 0.02. Against it: many elements per gene, or best shares close to 0.02.

### Added: links up to 100 kb next to 5 Mb (m84_100kb_build.py, m84_100kb_boxes.py, 2026-12-18, written before any number)
The lists stay long because weak elements far away reach 0.02 of a relative total. Second version with a distance limit, side by side; the 5 Mb lists stay.
- Only elements within 100 kb of the gene start (element middle) count, in the total and as links. share >= 0.02 of that total. All else unchanged, no top-N.
- ChIP-seq, ours at q 0.05, ours at p < 1e-5 and q < 1e-2; binding only, x H3K27ac, x H3K27me3 (H3K27me3 reported for the repressors). Not for the imputed data.
- Check: the same code with 5 Mb gives back the saved lists of all three sources.
- Tables: rows added to the pooled and per-TF sheets. Boxes: the two figures of the 5 Mb lists, redrawn with the 100 kb lists.

### Added: the TF in the original ABC design, two versions (m84_original_abc_build.py, m84_original_abc_boxes.py, 2026-12-18, written before any number)
Today's lists replace the accessibility by the TF signal and divide only by the sites of that TF. Two versions with the original candidate elements (m2c, 142,706 ATAC elements and promoters) and the sum over all of them, side by side with today's lists. Nothing is overwritten.
- P, the published ABC picks the links, the TF picks the sites: the m2c links unchanged (sqrt(ATAC x H3K27ac), score >= 0.02, 5 Mb, own promoter always linked as in the tool). TF to gene when a peak interval of the TF overlaps a candidate element that is linked to the gene. No padding, no top-N. Peaks: ChIP-seq sets (19 TFs, union of the files); ours at q 0.05, and at p < 1e-5 and q < 1e-2. Differs from the November rule (m38, m82 "current"): that one used the peak summit, and added every gene with a summit within 10 kb of its start.
- T, the TF in the activity: activity of every candidate element = sqrt(TF reads per million x mark reads per million); no reads, activity 0; no peak needed, no 5-read floor. Score = activity x contact over the sum over all candidate elements within 5 Mb, same Hi-C contact. Link at 0.02 or more; the own promoter needs 0.02 too; promoters of other genes count in the sum but do not link. No quantile normalisation to K562. Marks: H3K27ac; H3K27me3 for the repressors.
- T reads: ours = own fragments. ChIP-seq = read files already on Longleaf: CTCF, MAZ, SETDB1, ZBTB7A, ZIC2, ZNF282, ZNF777 (read starts, MAPQ 10, no duplicates, no input subtracted). The other 12 ChIP TFs have peak files only and are left out; no download.
- Checks: ATAC x H3K27ac with the same code gives back the m2c scores (difference under 0.001) and the m2c links; the candidate count is 142,706; the SETDB1 file is on hg38.
- Tables: rows appended to pooled and per_TF. For T also: elements with activity per gene, best share, share of the genes that pass. Boxes: P (19 TFs), T (7 TFs with reads, then ours for the repressors with H3K27me3).
- O1, overlap with the candidate elements (m84_open_site_overlap.py): per TF, peaks that touch a candidate element of the m2c run by 1 bp or more and peaks that do not (low-accessibility); share of the reads inside peaks that sit on a candidate element. ChIP-seq peaks of 19 TFs (reads for the 7 with read files), our peaks at q 0.05 and at p < 1e-5 and q < 1e-2 for 77 TFs. The share of the genome in candidate elements is given as context.
- T2 = T with the TF's own peaks added: candidate elements and peaks of the TF, overlapping ones merged; the rest as in T. ChIP-seq for the 7 TFs with reads; ours with the q 0.05 and with the standard peaks; H3K27me3 for the repressors. A merged element that contains a promoter element is a promoter: it links its own gene only.

### Added: P2, the published ABC with the TF's own peaks as extra sites (m84_original_abc_p2_build.py, m84_original_abc_p2_boxes.py, 2026-12-18, written before any number)
- Elements: the 142,706 candidate elements of m2c and the peak intervals of the TF, overlapping ones merged. Peaks: ChIP-seq (19 TFs, union of the files), ours at q 0.05, ours at p < 1e-5 and q < 1e-2 (77 TFs).
- Activity sqrt(ATAC x H3K27ac) as published. An untouched candidate element keeps its published activity. For a new or merged element the reads per million of both tracks are counted on it and put on the published normalised scale with the quantile map that the candidate elements of the same class define (promoter or not; a new site counts as not a promoter).
- Score = activity x contact over the sum over all elements within 5 Mb. TF to gene only through an element with a peak of the TF, at 0.02 or more; the own promoter is always linked when it has a peak and promoters of other genes do not link, as in P.
- Also: added low-accessibility sites (no candidate element touched) per TF, how many reach 0.02 for any gene, and tested genes linked only through such sites.
- Checks: without peaks the code gives back the published links; normalised ATAC x H3K27ac gives the published activity.

### Added: links from the TF's own peaks within 100 kb (m84_peak_regions_100kb.py, 2026-12-18, written before any number)
Asked for on 2026-12-18 18:09Z: the binding selects the candidate regions, the same binding times H3K27ac or H3K27me3 is the activity, 100 kb instead of 5 Mb. The Perturb-seq lists are left out for now: no scoring.
- Candidate regions: only the peaks of the TF, summit +/- 250 bp, overlapping ones merged. No promoters without a peak, no ATAC sites. ChIP-seq (19 TFs), ours at q 0.05 and at p < 1e-5 and q < 1e-2 (77 TFs).
- Activity: sqrt(binding x mark), reads per million of the mark in the region; binding = ChIP-seq peak strength or our reads per million. No 5-read floor, the peak call takes its place. H3K27ac for all TFs, H3K27me3 for the seven repressive TFs. No mark reads, no activity.
- Share = activity x Hi-C contact over the sum over the regions of the TF with the middle within 100 kb of the gene start. Link at 0.02 or more. A peak in a promoter links that gene only, as before.
- Difference from the 100 kb lists of earlier today: those also took every promoter as a region in our data, with the 5-read floor. For ChIP-seq nothing changes, since a region already needed a peak; check: the ChIP-seq lists must be the same.
- Reported: regions, links, linked genes (of the tested genes), overlap between TFs, linked genes with a single region, and how many more genes have any region with activity within 100 kb, to show what the 0.02 does.
- Added after the request for the same rows as before (m84_peak_regions_100kb_boxes.py, before any score was made): rows in binding_times_histone_all_links.xlsx with the usual columns against the knockdowns, and the two box plot figures. List sizes lead the report; the knockdown columns stand apart.

### Added: own peaks as the only regions, up to 2 Mb, and the imputed data (m84_peak_regions_2mb.py, m84_peak_regions_imputed.py, m84_peak_regions_tf_panels.py, 2026-12-18, written before any number)
Asked for on 2026-12-18 18:13Z: 2 Mb, since links can span 1 to 2 Mb, and an updated version of the 19-TF knockdown figure.
- The build of the 100 kb section with a 2 Mb limit (sum and links), next to 100 kb: ChIP-seq, ours at both peak cutoffs, x H3K27ac, x H3K27me3 for the repressors.
- Imputed (unmasked, no file for ZNF768), same rule: regions = the imputed sites of the TF only (1 kb bins), current sites and standard sites (MACS2, p < 1e-5 and q < 1e-2); activity sqrt(imputed cells with a call per million x mark); no read floor, no promoter bins without a site; 100 kb and 2 Mb.
- For 2 Mb also: linked genes whose best link (highest share) is more than 100 kb away.
- Rows in binding_times_histone_all_links.xlsx as before. Figure: one panel per ChIP TF, fold change after the knockdown of all tested genes and of ALL linked genes of the ChIP-seq, raw and imputed lists (x H3K27ac). Four copies: 100 kb and 2 Mb, each with q 0.05 peaks and current imputed sites, and with standard peaks and standard imputed sites.

### Added: own peaks as the only regions, up to 500 kb (m84_peak_regions_500kb.py, m84_peak_regions_imputed_500kb.py, 2026-12-18, written before any number)
Picked on a card on 2026-12-18 18:26Z ("Try 500 kb as well"). The same builds as for 100 kb and 2 Mb with a limit of 500 kb for the sum and the links: ChIP-seq, ours at both peak cutoffs, imputed unmasked on current and standard sites, x H3K27ac, x H3K27me3 for the repressors. First reported: list sizes at the three distances side by side. Rows go into binding_times_histone_all_links.xlsx. No figures until a distance is chosen. Check: for each TF the genes with any active region lie between those at 100 kb and at 2 Mb.

### Added: how much of the own-peak links comes from promoter peaks (m84_promoter_links_imputed.py, m84_promoter_share.py, 2026-12-18, written before any number)
After the remark of 2026-12-18 18:27Z that every read on a promoter is treated as a good one. A count on the peaks-only lists, no new links. x H3K27ac, 100 kb, 500 kb, 2 Mb.
- Own promoter: the region lies within 250 bp of the start of the gene (overlaps start +/- 250 bp). A region on the promoter of another gene cannot link to this gene, so all other links are through sites outside promoters.
- C1 per TF: linked genes whose best link (highest share, then nearest) is on the own promoter; genes linked only through the own promoter, only through other sites, through both; list size if own promoters may not link. They stay in the sum, so the other shares do not change.
- C2 sharing: for each promoter (start +/- 250 bp, identical ones once) with a peak in at least one TF, the share of the TFs that have a peak on it. The same for sites outside promoters: peak middles of all TFs taken left to right, one 500 bp window per group, a TF counts if a region of it overlaps the window. Median, and how many are in at least half and at least 90 % of the TFs with any peak.
- C3, ours: share of the reads of a TF in its peaks that lie in peaks on a promoter.
- Checks: list sizes must equal the saved ones.

### Added: our peaks, not reads, as the binding signal (m84_peak_strength_activity.py, 2026-12-18, written before any number)
Asked for on 2026-12-18 18:31Z: peaks as the input, not reads. In the peaks-only lists the regions are already peaks, but the binding part of the activity of our data was still the reads in the region. Here it is the strength of the peak (signal column of the MACS2 file, scaled to the median of the TF), as for ChIP-seq. No read counts of ours are used.
- Ours, q 0.05 and p < 1e-5 and q < 1e-2, 77 TFs; activity sqrt(peak strength x mark), H3K27ac, and H3K27me3 for the repressors; 100 kb, 500 kb, 2 Mb; share of 0.02 or more as before.
- Reported: list sizes next to the lists with reads, and how many genes differ. Expected before the run: little change in size, since a gene with a single peak has a share of 1 with either signal.

### Added: the same for the imputed data, peak strength as the signal (m84_imputed_peak_signal.py, m84_imputed_peak_strength.py, 2026-12-18, written before any number)
Asked for on 2026-12-18 18:34Z. Imputed, unmasked, 76 TFs (no file for ZNF768). The MACS2 signal column was not kept when the imputed sites were called, so the same call is run again and must give the same peaks, p and q.
- Regions: MACS2 peaks of the imputed calls only, 1 kb bins of the summits, at q 0.05 and at p < 1e-5 and q < 1e-2. The "current sites" (a cutoff on the number of cells) are not peaks and are left out here.
- Binding signal: the MACS2 signal column (highest of the bin, scaled to the median of the TF), no cell counts. Activity sqrt(signal x mark), H3K27ac, and H3K27me3 for the repressors; 100 kb, 500 kb, 2 Mb; share of 0.02 or more.
- Reported: list sizes next to the same regions with cell counts, and how many genes differ.
- Added before any number of the peak strength lists was made: the usual columns for both peak strength versions, raw and imputed (m84_peak_strength_table.py): list sizes, sharing between TFs, and apart from them the comparison with the knockdowns, next to the read and cell count versions.
- Found on the way: MACS2 places the summit of a flat-topped peak at a different base of the same plateau from run to run (0 to 1 % of the peaks); chromosome, p and q are the same, in the same order. The first summits stay in use and only take over the signal value.

### Added: links by their own strength instead of the share (m84_link_strength_floor.py, m84_link_strength_table.py, 2026-12-18, written before any number)
Why: with only the peaks of one TF, a lone peak has a share of 1 at any distance, so the distance limit does all the work.
- Link strength = sqrt(peak strength x mark) x Hi-C contact, as in the peak strength lists; links up to 2 Mb; no share. A peak on the promoter of another gene still cannot link.
- Floors per source and mark: the strength of a typical peak at 20, 50, 100 and 250 kb. Typical peak = median activity over all accepted peaks of all TFs of the source. Contact at a distance = median over all genes of the contact between the gene start and the points exactly that far up and downstream. A link counts at or above the floor.
- Sources: ChIP-seq (19 TFs), ours at q 0.05 and at p < 1e-5 and q < 1e-2, imputed unmasked at the same two cutoffs; x H3K27ac, x H3K27me3 for the 7 repressors.
- Next to the hard 100 kb list with a share of 0.02 or more: list sizes, sharing between TFs, best link over 100 and 500 kb, share of the hard 100 kb links that stay. Apart from them the knockdown comparison.
- All four floors are reported. None is picked by the knockdown result.
- Added source, before its numbers (mode mix): our raw peaks pick the sites, the imputed unmasked signal gives the strength. Signal = cells with an imputed call in the 1 kb bins the region touches, the highest bin, over the median of the regions of the TF with a call. 76 TFs (no file for ZNF768). Floors are those of the raw source at the same peak cutoff, so that the rows compare; the typical peak of this source is written next to it. Also the TF-gene pairs that differ from the raw lists at each floor.
- Signal step, fix: MACS2 lists some sub-peaks of one interval in another order between runs, so sub-peaks are paired by p and q inside the interval, not by row. Intervals, p and q must still equal the first call.
- Signal step, second fix: in 2 to 7 peaks per TF (5 TFs checked) MACS2 reports the other summit of the interval between runs, with another p. First call stays; the signal of these peaks is the median signal of the 51 peaks nearest in p. At most 10 peaks or 1 in 10,000 per TF, else the job stops.
- Two stricter floors added before their numbers (the owner chose link strength as the rule on 2026-12-18): a typical peak at 5 and at 10 kb, same definition, so six floors for every source. New files with "six" in the name. Also the spread of list sizes at 5, 10 and 20 kb and the three longest lists with their peak numbers. The choice of the floor is the owner's, not the knockdown result's.

### Added: the 19-TF figure with a minimum link strength (m84_link_strength_tf_panels.py, 2026-12-18, written before any number)
- The figure the owner asked for at 18:13Z, for the lists with floors of a typical peak at 5, 10 and 20 kb: all tested genes, ChIP-seq, raw, imputed (p < 1e-5 and q < 1e-2), x H3K27ac, all linked genes, one file per floor. The four earlier figures stay.
- Box lines for these and for the q 0.05 peaks and the raw peaks with imputed signal, and one workbook with all genes. No floor is chosen here.

### Added: the 19-TF figure with the published ABC score (m84_original_abc_p2_tf_panels.py, 2026-12-18, written before any number)
- On 2026-12-18 19:13Z the owner chose the published ABC score at 0.02 as the test for a link (P2 lists: own peaks added as sites), and did not like the floors of a typical peak at a set distance. The floor lists stay on disk and are not used further.
- Figure: all tested genes, ChIP-seq, raw; all linked genes; one file for the standard peaks and one for q 0.05. No imputed box, its use is open. Box lines and a workbook with every gene. Check: list sizes equal the saved P2 counts.

### Added: ChIP-seq, raw, imputed and random genes in one box plot (m84_original_abc_p2_imputed.py, m84_original_abc_p2_boxes_with_controls.py, 2026-12-18, written before any number)
Asked by the user on 2026-12-18 19:18Z, with their earlier 19-TF box plot: add the imputed data, write the number of peaks used and genes linked for each box, random genes with the control cell setting of 2026-12-17.
- Links: published ABC score at 0.02, own peaks added as sites (P2). Imputed: the unmasked version, its standard peaks (1 kb bins) enter as sites in the same way; no imputed signal in the score. Standard peaks (p < 1e-5, q < 1e-2) for ours and imputed. Check: two saved lists must come back.
- Random box: 1,000 random tested genes per TF in as many non-targeting control cells as the knockdown has, same lanes, against the remaining controls; draw 1 of 20 in the plot. One random box per TF, so a fixed number of genes, since the three lists differ in length.
- Boxes: quartiles, whiskers 5 to 95 %, TF order of the earlier plot. Above: CV, peaks put in (overlapping ones merged), linked genes.
- Changed before any box was drawn: both cutoffs (standard, and q at most 0.05), one figure each, ChIP-seq the same in both. Random box: as many genes as our raw list of that TF (as the ChIP-seq list where raw has none), as on 2026-12-17, not a fixed 1,000. TFs sorted by the CV of the new ChIP-seq lists, lists under 5 genes last. Also the peaks in a site with a link, and the summary rows (sizes, overlap, knockdowns) for the imputed lists. Check: the ChIP-seq and raw lists of all 19 TFs must come back.

### Added: H3K27me3 for the repressors in the published ABC score (m84_original_abc_p2_me3.py, m84_original_abc_p2_me3_table.py, 2026-12-18, written before any number)
The user's rule (2026-12-18 16:47Z, again 19:27Z): H3K27me3 for the repressors. The P2 lists had H3K27ac for all.
- EZH2, MTF2, PCGF6, RBBP4, RBBP7, SETDB1, HP1: activity sqrt(ATAC x H3K27me3) on all elements, the 142,706 and the own peaks. Contact, 5 Mb, share over all elements, 0.02, link only through an element with a peak: unchanged. So is the rule that a peak on the own promoter always links; those genes cannot change with the mark and are counted. H3K27me3 (GSE293622) has no published reference scale: reads per million as they are; ATAC on the published scale.
- Sources: ChIP-seq (EZH2, PCGF6, SETDB1, HP1), ours and imputed unmasked at both cutoffs. The H3K27ac lists stay. Check: the same code gives them back.
- Table per TF and source: peaks, peaks with a link, genes with each mark, genes in both, knockdown ratios apart. Figure with the H3K27me3 lists for the repressors, marked on the label, TF order as before.

### Added: ZBTB7A with H3K27me3 (m84_original_abc_p2_me3_zbtb7a.py, 2026-12-18, written before any number)
The user asked on 2026-12-18 20:00Z whether ZBTB7A is not repressive too. A side look: ZBTB7A alone, same code and rules as for the 7 repressors, all sources; table with both marks and box lines, no figure. The group of 7 stays as it is; ZBTB7A stays on H3K27ac in all current lists until the user decides.

### Added: the box plot with binding x histone mark (m84_binding_mark_peak_counts.py, m84_original_abc_p2_boxes_with_controls.py bind, 2026-12-18, written before any number of it)
The user on 2026-12-18 20:09Z, after hearing that the published score has ATAC x mark: "let's still use binding x ac/me". From here the lists are: own peaks as the only sites, activity sqrt(peak strength x H3K27ac), x H3K27me3 for the 7 repressors, Hi-C contact, 100 kb, share 0.02. These lists exist (link_strength_six, the rows "hard 100 kb"); nothing is linked again. The published ABC lists stay on disk.
- Figure as before: ChIP-seq, ours, imputed unmasked, random genes in control cells; both peak cutoffs; CV, peaks used, genes; TFs sorted by the CV of these ChIP-seq lists; box lines, workbook, summary rows. New count: peaks that make a link. Check: the saved lists must come back.

### Added: recall and precision of binding x histone mark (m84_binding_mark_recall_precision.py, 2026-12-18, written before any number of it)
Asked by the user 2026-12-18 20:19Z. The lists of the last box plot, |z| >= 2.5: hits over linked genes (precision) and over knockdown genes (recall), pooled and per TF, next to the mean of 1,000 draws of random tested genes of the same expression. 19 ChIP TFs and 77 TFs; five sources. A TF without a list counts in the recall. Table only; it picks no cutoff.
- Same table for the published ABC score lists (P2, H3K27me3 for the repressors), asked by the coordinator; both as new sheets in the box plot workbook (argument published).

### Added: ChIP-seq cutoff sweep (m84_chip_sweep_build.py, m84_chip_sweep.py, 2026-12-18, written before any number of it)
The user, 2026-12-18 20:34Z: ChIP-seq should look clearly better than our raw data; adjust all the cutoffs on ChIP-seq first. This step tunes on the knockdowns, on the user's word, on ChIP-seq only (19 TFs); our data and imputed are left out. Current lists and figures stay.
- Links: binding x mark as now. Baseline: all peaks, 100 kb, share 0.02, no strength cutoff, |z| >= 2.5.
- S1, one at a time: distance 2, 5, 10, 20, 50, 100 kb; strongest peaks per TF all, 50, 25, 10 %; link strength above the 50th, 75th, 90th, 95th percentile of the baseline links, one value for all TFs; share 0.02, 0.1, 0.3, 0.5; |z| 2, 2.5, 3, 4, 5.
- S2: 600 settings (distance x peaks x strength x |z|, share 0.02). Chosen on genes of odd chromosomes by the ratio over random genes of the same expression, median list of 100 genes or more; the 10 best are scored on the even chromosomes and X. The even numbers count. All 600 are kept in the table.
- Baseline and the 3 best: own over swapped lists, rows per TF. The baseline lists must equal the saved ones.
- Amended before any number: not the 10 best by ratio (that ends in tiny lists, which the user rejected on 2026-12-17), but for each recall of at least 40, 20, 10, 5 % on the odd half the 3 settings with the highest precision at |z| >= 2.5. Precision rises by itself with a looser |z| rule, so over all |z| rules the choice is by the ratio, shown apart. Swapped lists and rows per TF for the baseline and the first at each recall.

### Added: do the distal ChIP-seq links carry signal (m84_chip_sweep_distal.py, 2026-12-18, written before any number of it)
The user, 2026-12-18 20:47Z: 20 kb removes longer distal enhancer links. So the 100 kb limit stays in view. Question: genes of the baseline ChIP-seq lists linked only from beyond 20 kb (20 to 50, 50 to 100 kb), all and by peak strength and link strength, hits over random genes of the same expression. Then 100 kb lists where only the distal peaks must be stronger. |z| 2.5 (odd and even halves beside) and 4. All settings are printed.

### Added: near and distal links of four 100 kb settings (m84_chip_sweep_distal2.py, 2026-12-18, written before any number of it)
ChIP-seq only, 19 TFs, share 0.02, |z| >= 2.5, all at 100 kb: all peaks; strongest 50 %; minimum link strength above the pooled 50th percentile; both. Share of links, and of pairs by their nearest linking peak, beyond 20 and 50 kb. Pairs with a linking peak within 20 kb against pairs linked only from beyond: hits over 1,000 draws of the same expression. Nothing is built for our data or imputed.

### Added: fewer genes per peak (m84_chip_sweep_per_peak.py, 2026-12-18, written before any number of it)
The user, 2026-12-18 20:48Z: the problem is that we model too many links to the genes. Counts on ChIP-seq (baseline): genes per linking peak, peaks per linked gene, TFs per gene. Then a peak links only its 3, 2 or 1 strongest genes (strength x mark x contact) instead of every gene that passes, 100 kb, share 0.02, all peaks and the strongest 50 %. No distance rule is added. |z| 2.5, odd and even halves, |z| 4, distal-only pairs. All eight settings are printed.

### Added: ENCODE ChIP-seq peaks called again (m84_chip_recall.py, m84_chip_recall_lists.py, 2026-12-18, written before any number of it)
The user, 2026-12-18: all ChIP-seq peaks with p < 1e-5 and q < 1e-2 stay, nothing is dropped (20:51Z); for the 7 ENCODE sets without p values "let's try a recalling" (20:53Z). All are HEK293 (not 293T), GRCh38 alignments of ENCODE4, filtered and without duplicates.
- Here already (sizes equal ENCODE; md5 is checked in the job): CTCF ENCSR000DTW ENCFF139DCW 0.53 GB, ENCFF474ZKB 0.29, control ENCFF064SFP 0.61; MAZ ENCSR290SSQ ENCFF085SQS 5.83, ENCFF298ZTU 2.47; ZBTB7A ENCSR773REP ENCFF559CGO 6.39, ENCFF421CTJ 3.40; ZIC2 ENCSR728MWW ENCFF156XLC 5.11, ENCFF042EMQ 4.99; ZNF777 ENCSR295BIP ENCFF436UNS 6.13, ENCFF859NFR 7.10; control of these four and ZNF768: ENCODE's pooled control ENCFF757KLZ 11.03; SETDB1 ENCSR348AGV ENCFF271LDX 1.00 (one replicate).
- Not here: ZNF768 ENCSR070HWF ENCFF921GNM 5.66 GB and ENCFF589XGU 9.94 GB; SETDB1 control ENCSR938LXW ENCFF029VLD 0.88 GB. They wait for the user's yes to the download. The other five go first.
- Call: MACS2 -q 0.01, replicates pooled in one call as for ZNF282, against the control (ZNF282 had none). Paired-end sets with their real fragments (BAMPE); single-end sets --nomodel with ENCODE's fragment length (CTCF 110, SETDB1 270; ZNF282 100). Then p < 1e-5 and q < 1e-2. No blacklist filter, as for ZNF282.
- Table against the ENCODE peaks (1 bp overlap). Lists: own peaks, 100 kb, share 0.02, H3K27me3 for SETDB1, the other TFs unchanged. |z| >= 2.5, 19 TFs, next to the present lists; rows per re-called TF; box lines. New files in out/chip_recall.

### Added: one gene per peak on our data (m84_one_gene_per_peak.py, 2026-12-18, written before any number on our data)
Test only, no main list or figure changes. Binding x mark, H3K27me3 for the 7 repressors, 100 kb, share 0.02, all peaks kept (ours q < 0.05, imputed unmasked q < 0.05, ChIP-seq as now). Every gene that passes, against one: each peak links only the passing gene with the highest strength x mark x contact, ties to the nearer. ChIP-seq gave 1.07 to 1.09 before.
- 19 ChIP TFs and 77 TFs (imputed 18 and 76): list sizes, pairs, pairs linked only from beyond 20 kb, precision, recall, ratio over random genes of the same expression (|z| >= 2.5), own over swapped. TFs per gene and genes per peak. The every-gene lists must equal the saved ones.

### Added: several genes per peak only with evidence (m84_super_enhancer_links.py, 2026-12-18, written before any number of it)
The user, 2026-12-18 20:58Z: 40 % of the ChIP-seq peaks with 2 or more genes must be wrong, they can't all be super-enhancers; but one gene per peak rules a super-enhancer out. So: a peak links its strongest passing gene; every gene whose own promoter it sits on; and all passing genes only if it lies in a super-enhancer.
- Super-enhancers as ROSE does: H3K27ac of HEK293T (SRX18002015/16), MACS2 q 0.01 (no input here), peaks within 2.5 kb of a gene start left out, stitched within 12.5 kb, ranked by reads, cut at slope 1.
- Counts: peaks with 2 or more genes that lie in a super-enhancer, on a shared promoter, or neither. Scores as before for: every gene, one, one + promoter, one + promoter + super-enhancer; and the extra links alone, in and outside super-enhancers. ChIP-seq (19) and ours q < 0.05 (19 and 77). Test only, no peaks dropped, 100 kb.

### Amended: several genes per peak only with evidence (2026-12-18, before any number of it)
- The build scripts stopped on a name set twice (H_); renamed, nothing else changed. No number had come out.
- A genome-wide HEK293T list is already here and becomes the main one: SEdb SE_02_1951, hg38, 342 super-enhancers (results_3d_model/se_sedb). Our own ROSE-like call stays as a second version.
- Rule (b): in a super-enhancer every passing gene, every other peak only its strongest gene (one_SE). The version with shared promoters stays as an extra row. Added: share of all peaks in a super-enhancer, and of pairs linked only from beyond 20 kb. Extra links alone are counted over one gene per peak.

### Added: the three missing ENCODE files (2026-12-18)
The user's yes of 20:59Z: ENCFF921GNM and ENCFF589XGU (ZNF768) and ENCFF029VLD (SETDB1 control) from encodeproject.org, 16.5 GB (m84_chip_recall_fetch.sh, md5 checked). Then ZNF768 and SETDB1 are called as the other five, and table, lists and scores are made again with all 7 (seven_recalled).

### Added: a peak keeps the genes nearly as strong as its best one (m84_relative_links.py, 2026-12-18, written before any number of it)
The user, 21:03Z: only super-enhancer peaks with several genes "look weird", too much information given. So one rule for every peak without any label: its strongest gene, and every other passing gene with at least 0.5 (or 0.25) of that strength. Share 0.02 stays on top, all peaks, 100 kb. 0.5 and 0.25 are fixed here, not picked by the result.
- Rows: every gene, relative 0.25, relative 0.5, SEdb super-enhancer rule, one gene. ChIP-seq (19 TFs), ours q < 0.05 (19 and 77). Columns as before plus the share of linking peaks with 2 or more genes. For peaks that keep 2 at 0.5: distance to the first and second gene. Test only.

### Added: best gene plus half as strong, with the re-called ChIP-seq peaks (m84_best_gene_half.py, m84_best_gene_half_boxes.py, 2026-12-20, written before any number on the re-called peaks or the imputed data)
A peak links to its strongest gene and to every other passing gene with at least half of that strength; everything else as now (binding x H3K27ac, H3K27me3 for the 7 repressors, x contact, 100 kb, share 0.02, all peaks). The user agreed to this rule as a test (2026-12-18 21:05Z); every-gene lists and figures stay.
- ChIP-seq 19 TFs with the 7 ENCODE sets re-called, our raw q < 0.05 peaks (77 TFs), imputed unmasked q < 0.05 (76 TFs). The every-gene lists must equal the saved ones, ours the earlier relative 0.5 lists.
- Rows as before, every gene next to the new rule, |z| >= 2.5; per TF for the 19. Box plot and workbook as new files.

### Added: overlap of the links with the Hi-C loops (m84_loop_overlap.py, 2026-12-20, written before any number of it)
The user, 2026-12-20 00:58Z: what is the overlap of the ABC links with the Hi-C loops, and how is Hi-C used as contact? Loops: Peakachu, score 0.7 or more, WT HEK293T, 5 kb and 10 kb calls together.
- A link is on a loop when the peak overlaps one anchor and the gene start lies in the other anchor of the same loop; anchors widened by 5 kb (main) or 30 kb (as in Figure 3). All links, and distal ones (over 20 kb).
- Compared with: the same genes with a position at the distance of another link of that TF, random side (1,000 draws); and the TF's own peaks within 100 kb of a tested gene that are not linked, same distances. Hi-C contact is part of the score, so some excess is expected by construction.
- ChIP-seq (re-called, 19), ours q < 0.05 (19 and 77); every gene, and best gene plus half as strong. Loops of up to 100 kb that carry a link. Pairs linked only over 20 kb, with and without a link on a loop: knockdown genes against random ones.

### Added: a Hi-C contact requirement (m84_contact_sweep.py, 2026-12-20, written before any number of it)
The user, 2026-12-20 01:19Z: few distal links on a loop means something is wrong on the contact side; look back at the contact cutoff of the original model. Test only.
- Rows, every-gene rule, all peaks, 100 kb, share 0.02: (1) as now; (2) Hi-C value only, no added distance term and no power law for the 69 weak genes, no value = no link; (3 to 5) as 2 and the Hi-C value at least 1, 1.5 or 2 times the expected one. Expected = median over both sides of all tested gene starts at that number of 5 kb bins, missing = 0. Same and neighbouring bin as the gene start: kept as in 2. Rows 3 to 5 only remove links of row 2, shares are not computed again.
- ChIP-seq (re-called, 19), ours q < 0.05 (19, 77). Links over 20 kb on a loop (+5 kb) against random positions (200 draws); knockdown rows as before; observed over expected of the present distal links. Loops come from the same Hi-C map, so more loop overlap in rows 3 to 5 is expected by construction.

### Amended: a Hi-C contact requirement (2026-12-20, before any number of it)
- The published code v1.1.2 adds to every contact the power law at the pair's own distance (pseudocount distance 5 kb). The original paper (Fulco et al. 2019, doi 10.1038/s41588-019-0538-0, Methods) adds only the contact expected at 1 Mb for pairs within 1 Mb. New row 2: our build with that original term. The Hi-C only and observed over expected rows follow as planned.
- The first jobs stopped on a syntax error of the script (starred index) before any number.

### Added: genes per linking peak for the contact rows (m84_contact_sweep_genes_per_peak.py, 2026-12-20, written before its numbers)
Share of linking peaks that link 2 or more (3 or more) tested genes, for each row of the contact test, ChIP-seq (19) and ours q < 0.05 (19, 77). Same links as the test; nothing is written.

### Added: contact at least 1.5 times typical, and loops as the only contact (2026-12-20, written before any number of it)
The user, 2026-12-20 01:29Z: "try the 1.5 times Hi-C first, and also please see if we only use the Hi-C loops as the contact, and check the recall and precision".
- Contact lists (m84_contact_rules.py, new files contact_at_least_1.5_times_typical): the rule of row ">= 1.5 x" of the contact test, for ChIP-seq (19, re-called), ours raw q < 0.05 (77) and imputed unmasked q < 0.05 (76). Checks: the present rule gives the saved lists; ChIP-seq and ours equal the lists of the contact test. Box plot in the usual form (m84_contact_rules_boxes.py).
- Loops as contact, ChIP-seq and ours: contact 1 if the peak touches one anchor and the gene start lies in the other anchor of the same loop (Peakachu 0.7, anchors + 5 kb each side), else 0; strength sqrt(peak strength x mark) x contact; share 0.02 among the peaks of the TF with contact 1. (a) loops only, peak within 100 kb of the gene start; (b) as a, and peaks in the same or neighbouring 5 kb bin as the gene start get contact 1 too; (c) as b with loops up to 2 Mb. The number of near links of the contact rule that b and c keep is reported.
- Scores as before: |z| >= 2.5, 1,000 random sets of the same expression, own over swapped knockdowns.

### Added: the same genes in control cells as the control box (m84_contact_rules_boxes.py now | contact, 2026-12-20, written before its numbers)
The user, 2026-12-20 01:34Z (asked by the PI): the negative control must be the exact gene list of the model, measured in control cells, one control box beside each of ChIP-seq, raw and imputed.
- Control box = the linked genes of that list and TF, fold change in as many non-targeting control cells as the knockdown has, same lanes, against the remaining control cells; draw 1 of 20 in the plot, CV of all 20 draws in the table. The box of random genes is left out. Sets: the present lists (every gene per peak) and the lists with contact at least 1.5 times typical. The script replaces the plot of the old design planned above, which was never run. New files; earlier plots stay.
- Reading aid (m84_control_cv_linked_and_not.py now | contact, written before its numbers): the same knockdown CV over control CV for the tested genes that the list does not link. If it is as high, the wider knockdown boxes are no sign of the links.

### Added: one plot per TF (m84_contact_rules_one_plot_per_tf.py now | contact, 2026-12-20)
The user, 2026-12-20 01:49Z: "let each TF be one individual plot". The same boxes and numbers as the two figures with the same genes in control cells, one PNG per TF and one for all 19, each with its own y axis range. No new numbers.

### Added: is the shift of the boxes special to the linked genes (m84_median_shift_linked_and_not.py now | contact, 2026-12-20, written before its numbers)
The user, 2026-12-20 03:15Z, sees a good trend in the plots. Per TF and list: median fold change of the linked and of the not linked tested genes, knockdown and 20 control draws; the difference linked minus not linked, and the CV of linked over not linked, each against the same in the 20 control draws. A shift or a wider box that the not linked genes share is an effect of the knockdown, not of the links.

### Added: all tested genes as another box (m84_contact_rules_one_plot_per_tf_all_genes.py now | contact, 2026-12-20)
The user, 2026-12-20 03:16Z, from the PI: another box for each TF, the distribution of all genes as before. All tested genes of the TF, linked or not, after its knockdown (grey), beside the six boxes of the plots per TF. New folders, nothing else changed.
- Changed the same day, before any number was read: all tested genes as a pair, after the knockdown and in control cells (draw 1 of 20, CV of all 20), first pair of each TF, in the big figures and the plots per TF (m84_all_genes_box.py, m84_all_genes_box_one_plot_per_tf.py; now | contact). The contact rule of at least 1.5 times typical is the main rule since 2026-12-20 01:49Z (the user's pick). Check: the six other boxes print the same lines as before.

### Added: why the imputed data link so many genes, and stricter versions (m84_imputed_why_bins.py, m84_imputed_atac_control.py, m84_imputed_why.py, 2026-12-20, written before any number of it)
The user, 2026-12-20 05:37Z: "We are still getting way too much links from the imputed data.. Please continue to iterate and check why..". Tests on new files; no list, figure or rule is replaced, and no row is picked here. Imputed = unmasked, no file for ZNF768. Main rule everywhere: sqrt(peak strength x H3K27ac; H3K27me3 for the 7 repressors) x Hi-C value, 100 kb, share 0.02, every gene per peak, Hi-C value at least 1.5 times typical outside the same and neighbouring 5 kb bin. The present rule of the code stays: a peak on the promoter of another gene cannot link.
- Calls: per TF the raw calls (cell x 1 kb bin) and the calls added by the imputation; share of each in bins that touch an ATAC peak (data/HEK293T_ATAC_union3.bed.gz); in those bins Spearman of the added calls with the OmniATAC reads and with the TF's own raw calls; Spearman between TFs, raw and added.
- W1, per TF and pooled, imputed (18 and 76), raw q 0.05 (19 and 77), re-called ChIP-seq (19): linked genes with a linking peak on their own promoter (start +/- 250 bp); without one but with a linking peak in the same or neighbouring 5 kb bin; linked only from further away. Tested gene starts with a peak within 250 bp and within 5 kb (edge of the peak). Peaks within 250 bp and 5 kb of a tested gene start. Peaks that touch an ATAC peak. For the ChIP TFs: share of the sites of TF t inside the ChIP-seq peaks of t, over the mean share of the sites of the other TFs inside the same ChIP-seq peaks.
- W2 rows: 0 as saved; 1 without links of a peak to the gene whose promoter it sits on (the peak stays in the share); 2 only links from beyond the neighbouring bin; 3 peaks at p < 1e-5 and q < 1e-2; 4 q < 1e-5; 5 q < 1e-10; 6a and 6b peaks called over ATAC, q 0.05. Rows 0 to 2 also for raw and ChIP-seq. Row 0 must equal the saved lists.
- Rows 6: same MACS2 call as now plus -c: OmniATAC reads (4 replicates merged, Tn5 ends), each end put at the centre of its 1 kb bin as the imputed calls are, drawn at random without replacement down to the fixed number printed by step 1 (1.2 times the largest imputed TF, at most all). 6a: the default scaling of MACS2 (total to total). 6b: --ratio = imputed calls over ATAC reads within the bins that touch an ATAC peak, so that a TF whose calls only follow ATAC comes out near 1 at ATAC peaks. Signal column = fold over that background.
- Scores: |z| >= 2.5, all cells, 1,000 random sets of the same expression; median peaks, genes, share of tested genes, pairs, precision, recall, ratio and its range, median TFs per gene.

### Added: one change at a time from the main rule (m84_parameter_sweep.py, 2026-12-20, written before any number of it)
The user, 2026-12-20 05:41Z: try everything on the linking problem, see which settings help the ABC model, and for each setting the number of peaks put in and of genes linked per TF. Tests on new files; the main rule and lists stay; no row is picked here.
- Base = main rule: own peaks, sqrt(peak strength x H3K27ac; H3K27me3 for the 7 repressors) x Hi-C value, share 0.02 among the peaks of the TF, 100 kb, every gene per peak, Hi-C value at least 1.5 times typical beyond the neighbouring 5 kb bin. ChIP-seq re-called (19), ours q 0.05 (19, 77), imputed unmasked q 0.05 (18, 76). Must equal the saved lists.
- P1 share 0.05, 0.10, 0.20. P2 window 50, 250, 500 kb, 1 Mb (sum and links; typical value extended to that distance; where the typical value is 0 any Hi-C value above 0 passes). P3 contact at least 1, 2, 3 times typical (1 and 2 must equal the contact test for ChIP-seq and ours). P4 peaks: ChIP-seq q < 1e-5, q < 1e-10; ours q 0.01, and p < 1e-5 with q < 1e-2; imputed p < 1e-5 with q < 1e-2, q < 1e-5, q < 1e-10. P5 only peaks that overlap a mark peak count, others get activity 0: H3K27ac MACS2 q 0.01 (SRX18002015/16, out/super_enhancers), H3K27me3 of HEK293T control cells (GSM3715318, hg38, only 6,003 peaks, so this part is weak); also scored without the 7 repressors. P6 peak strength only. P7 no own-promoter links; only links beyond the neighbouring bin (must equal the W2 rows).
- Per TF and setting: regions put in (merged peaks), regions with a link, links, genes, share of tested genes, precision, recall with the random values (1,000 sets of the same expression), ratio and range. Pooled rows and medians over TFs; TFs per gene.
- About 55 rows are compared with the same knockdowns, so a ratio just above 1 in single rows is expected by chance. One combination of the two best single changes per source only if a single change gives a whole range above 1.00 (ours, imputed) or a lower end above 1.11 (ChIP-seq).

### Added: is a ratio above 1 in the sweep tied to the right TF (m84_parameter_sweep_swapped.py, 2026-12-20, after the W2 rows 0 to 5, before any number of this check)
Imputed rows 1 and 2 came out at 1.03 to 1.06 times random with the range just above 1. Check for every row of W2 and of the sweep: the same lists against the knockdowns of other TFs (own over swapped with its p, as in the earlier tables). If the swapped knockdowns give the same ratio, the gain comes from genes that respond to many knockdowns, not from the links of the TF. A check of the score only; links are never chosen by it.

### Added: the one combination, and ChIP-seq agreement of the imputed peaks called over ATAC (m84_imputed_combination.py, 2026-12-20, after the sweep, before its own numbers)
- Condition of the sweep: only the imputed data meet it (range above 1.00: no own-promoter links; only links beyond the neighbouring bin; for 76 TFs also the peaks called over ATAC, 6a and 6b). ChIP-seq does not (highest lower end 1.107 for peaks on a mark peak, below 1.11) and ours does not (q < 0.01: 0.998). The two promoter rows are nested, so together they are the second one. Combination run: 6a with only links beyond the neighbouring bin. Scored against random genes and against the knockdowns of other TFs.
- The sites of 6a and 6b against ChIP-seq as in W1: share of the sites of TF t inside its ChIP-seq peaks over the mean share of the other TFs.
- Workbook of the sweep: three sheets added (right or wrong TF for every row, W2 and combination rows, peaks and genes per TF of rows 6a, 6b and the combination).
