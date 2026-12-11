# m70: before / after knockdown plot at |z| >= 2

Redraw of the 12-07 proposal (m65_fc15_cv / m65b before/after plots) with the current benchmark, |z| >= 2. Display only; no rule or benchmark changes. Old files kept.

Data: m57 prefix (Stage 1 links CUR, q <= 0.05, promoter + ABC + 10 kb, 183,470; Z, OK); expression as m65b (m50 unit means: knockdown = TF's top-25 % sgRNA cells, control = lane-matched non-targeting cells), log2(CP10k + 1).

Per TF with links (56):
- Linked set = the TF's Stage 1 linked genes. Random set = genes not linked to the TF, matched per control-expression decile (deciles of the TF's control CP10k over its testable genes), without replacement; a decile that runs short borrows from the nearest deciles (d +/- 1, +/- 2, ...). If the TF has more links than non-linked genes, the linked list is subsampled at random to the number of non-linked genes and both panels use that n (stated in the figure note).
- 1,000 random draws per TF, numpy default_rng(20261211 + TF index); draw 0 is plotted. Share of genes with |z| >= 2 (up z >= 2, down z <= -2); random median, 2.5-97.5 %, min-max; empirical p = (1 + #draws with share >= linked) / 1,001.

Figures (palette option C: up #C8553D, down #3B6FB6, grey #9A9A9A; Arial / Liberation Sans; live text in PDF / SVG; slide >= 12 pt; paper version):
- Per TF: left "ABC-linked genes (n = ...)", middle "Random genes, same expression (n = ...)", each with "up n, down n" under the title; one line per gene control -> knockdown, grey |z| < 2, coloured |z| >= 2 drawn on top; box plot at each end; shared y = log2(CP10k + 1). Right narrow panel: share of genes with |z| >= 2, up and down stacked, linked vs random (draw 0), percentage written, random bar with the 1,000-draw min-max as an error bar.
- Examples: NRF1, E4F1, DNMT1, CTCF, HOXB8 and the median-precision TF (median Stage 1 precision at |z| >= 2 among the 56; m65b rule). All-TF PDF (one page per TF, slide version).
- Pooled: paired dot plot, share |z| >= 2 linked vs matched random (median of 1,000), one line per TF; note with TFs above / below and the median difference.

Outputs: plots/before_after_z2_<TF>_{slide,paper}.{png,pdf,svg}, plots/before_after_z2_all_TFs.pdf, plots/linked_vs_random_share_z2_{slide,paper}.{png,pdf,svg}, out/before_after_z2_counts.xlsx.

## Amendment 1 (2026-12-11): target-rule cutoff sweep

Question (user, 12-11): does a harsher definition of a target gene make linked genes beat matched random genes? Report only; nothing is chosen, the benchmark stays |z| >= 2, nothing earlier is replaced.

Target rules: |z| >= 2, 2.5, 3, 4, 5; top 100 and top 300 genes per TF by |z| (testable genes, ties by gene order).

Per rule:
1. Total targets, median per TF, TFs with >= 50 targets; real / chance (same rule on the 10 control-cell z draws, m67 noise_z z_full; for top-N rules the count is fixed, so real / chance is 1 by construction and not informative); split-half repeat ratio (repeat / expected if independent; knockdown halves from m66 halves.npz, control halves from noise_z z_halves; m67_z.py method).
2. Stage 1 (183,470 links): in both, precision, recall, base rate, share linked, precision / base rate; all 63 TFs, development 43, held-out 20 (m64 tf_set).
3. Linked vs random genes, m70 design (equal n, 1,000 draws). Scheme a: control-expression decile, the m70 draws exactly (same seed and order, so |z| >= 2 reproduces m70). Scheme b: control-expression decile x the gene's number of other panel TFs that link it (bins 0, 1-2, 3-5, 6-10, 11-20, > 20), borrowing from the nearest stratum (|decile step| + |bin step|), default_rng(20262211 + TF index). Per TF: linked share, random median, min, max, p (NA for subsampled TFs). Per rule: TFs linked higher / lower than the random median, testable TFs with p < 0.05, pooled ratio = sum of linked targets / sum of random-median targets.
4. m69 B2 margin-kept swap (curveball): observed in-both / null mean and one-sided p, 1,000 samples; all Stage 1 links (burn 20,000, thin 300) and own-promoter links (burn 10,000, thin 200). One chain per link set; every rule read from the same samples. Seed 20261211.
5. Points 2 and 4 for bulk ChIP links of the 7 TFs (m69 E: rule_abc + 10 kb window on the held peak files; chain burn 5,000, thin 100), with our links for the same 7 TFs alongside.

Outputs: out/cutoff_sweep.xlsx; sheets Cutoff_sweep and Cutoff_sweep_per_TF added to out/before_after_z2_counts.xlsx (per_TF and notes kept); plots/linked_vs_random_by_z_cutoff_{slide,paper}.{png,pdf,svg}.

## Amendment 2 (2026-12-11): links per TF x target rule

Question (user, 12-11 16:22Z): is precision poor because too many links were called? Report only; nothing is chosen.

Link sets: top 100, 300, 1,000 and 3,000 Stage 1 links per TF ranked by peak strength (S_cur, the m69 topn rule; TFs with fewer links keep all), and all links. Target rules: the 7 rules of Amendment 1.

Per link set x rule: precision, base rate, precision / base rate and number of TFs with links, for all 63, development 43 and held-out 20; linked vs random genes pooled over TFs (expression-decile matched as m70, random from genes outside the TF's full Stage 1 list, 200 draws per TF, linked list subsampled if longer than the pool); B2 swap ratio and one-sided p (curveball within the link set, 200 samples, burn 10,000, thin 200, seed 20261211).

Outputs: out/links_per_tf_sweep.xlsx; sheet Links_per_TF added to out/before_after_z2_counts.xlsx; plots/precision_by_links_per_TF_and_cutoff_{slide,paper}.{png,pdf,svg}. Submitted after the Amendment 1 full run.
