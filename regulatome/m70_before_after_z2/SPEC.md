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
