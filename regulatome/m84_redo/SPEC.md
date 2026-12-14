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
