# Round 13: stricter ChIP cutoff, and differential sites from our data first (declared 2026-12-07, before any result)
User (2026-12-07 03:03Z): "We might be too loose on the ChIP-seq data ... try to use q < 1 * 10^-5, also, we can try to do
this opposite, we calculate the differential for the raw/imputed data first, and then place in the ChIP and plot the
tornado". Outputs are alternatives in fig2_final until the user picks.

## Cutoff actually used in round 11
padj < 0.05 and shrunken LFC > 1 (DESeq2 ~ChIP, ashr; round11_chipdeseq2/SPEC.md 5), not q < 0.001.

## 13a. Stricter ChIP cutoff (no refit)
Round 11 DESeq2 results reused. Differential = padj < 1e-5 and shrunken LFC > 1. Tornado exactly as
fig2_tornado_chipdeseq2: up to 1,000 per ChIP by LFC (with that ChIP's summit), sorted by the block's own ChIP signal;
bulk ChIPs + our 6 TFs raw (+-2 kb, 50 bp, CPM, full depth); imputed version (+-10 kb, native 1 kb bins, Mdrop5).
Reported: n per ChIP, our-TF peak/flank 6x6 and own-block rank. Outputs fig2_tornado_chipdeseq2_q1e5(+_imputed).

## 13b. Differential sites from our data first, then ChIP at those sites
DESeq2 on our data gave 0 differential peaks (rounds 9/9b: dispersion ~31), so a count test is used instead.
- Raw: sites = union of our 6 TFs' lab MACS2 peaks (q < 0.05), summit +-250 bp, merged, chr1-22 + X, blacklist removed.
  Read 5' ends per site per TF, each TF binomially thinned to ZNF777 depth (420,339 reads, seed 11), so the 6 TFs have
  equal depth. Test per site and TF: one-sided binomial, x_TF out of n = x_TF + x_other5 with p0 = 1/6; fold change =
  x_TF / (x_other5 / 5). Differential = BH q < 0.05 (over all sites, per TF) and FC > 2. Site centre for TF t = the
  summit of t's strongest peak in the site (site midpoint if t has none).
- Imputed: Mdrop5 imputed matrix (inputs/imp79_mdrop5.npz: raw-positive cells kept + model calls, i.e. keep_raw), all
  1 kb bins inside the mask. Per bin and TF: positive cells c_t = fraction x n_cells(t); test c_t vs the other 5 pooled,
  one-sided binomial with p0 = n_cells(t) / sum n_cells(6); FC = frac_t / mean frac of the other 5. BH q < 0.05 and
  FC > 2. Also reported (n only): the same on the model-added-only matrix (imp79_mdrop5_added.npz).
- Tornados: rows = up to 1,000 sites per our TF (most significant first, then sorted by our TF's signal, high on top);
  columns = 6 bulk ChIPs (grey) then our 6 TFs. Raw: +-2 kb at 50 bp (CPM, full depth). Imputed: ChIP +-5 kb at 100 bp,
  ours +-10 kb at 1 kb (centre = bin centre). Outputs fig2_tornado_ourdiff_raw, fig2_tornado_ourdiff_imputed.
- Reported per block: ChIP peak/flank 6x6 (ChIP x block; +-100 bp vs 1.5-2 kb for raw, +-200 bp vs 4-5 kb for imputed),
  own-block rank of the matching ChIP, and the fraction of site centres within 250 bp of each ChIP's peaks (6x6).
Scripts: downstream/fig2_qc/r13_*.py; panel paper_figures/fig2/panels/k_tornado13.py. No changes after results.
