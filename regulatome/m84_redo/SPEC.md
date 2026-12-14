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
