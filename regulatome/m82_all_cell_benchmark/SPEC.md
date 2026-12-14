# m82: all-cell Perturb-seq benchmark, and Stage 1 scored on it (spec, 2026-12-14, written before any number of this run)

Decision (2026-12-14 20:07Z, decision card in the project chat): "Switch to all cells". Benchmark, Stage 1, Stage 2 and the TF-specific ABC are scored on the all-cell z; the top 25 % stays as a side table. Basis: m78.

Benchmark: m78 z "all": every cell of a knockdown unit that passes the guide filter (units with >= 25 cells; constructs averaged) against all non-targeting cells of the same lanes; 11,228 genes; own gene removed. 77 of the 79 panel TFs (not GLYR1, SREBF2). Target = |z| >= 2 on this z; |z| >= 3 also reported. z_top25 and everything built on it stay where they are.
Split: split_v1 (m6, sealed) already holds 76 of the 77 TFs, 13 of the 14 new ones included, so nothing is drawn again. Only ZNF367 is new: held out with probability 1/3, numpy default_rng(20261214).random() = 0.5851 -> development. The result is split_v2 = split_v1 + ZNF367.
Stage 1 links unchanged (lab MACS2 q <= 0.05; promoter, ABC >= 0.02, 10 kb).
Readouts: links, targets, in both, precision, recall, base rate at |z| >= 2 and >= 3, for 77 and 63 TFs, all / development / held out; observed in-both / mean of 1,000 margin-kept swaps (m69 B2; its own chain for the 77 and for the 63) with one-sided p; per-TF table; the top 25 % numbers beside the 63.
Checks: links of the 63 TFs = Stage 1; summed ABC of linked elements = m64; reads within 10 and 50 kb = m75.
Outputs: out/benchmark_all_cells.npz, benchmark_all_cells_z.tsv.gz, benchmark_all_cells_targets_z2.tsv.gz, split_v2.tsv, stage1_all_cells.xlsx. Mac: perturbseq_matrix/all_cells_benchmark/.
