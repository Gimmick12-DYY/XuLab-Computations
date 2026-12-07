# Round 13c: raw reverse direction at full depth (declared 2026-12-07, before any result)
13b raw (thinned to 420,339 reads per TF) gave 0-5 sites per TF: too few reads per site. 13c removes the thinning.
- Sites as 13b: union of our 6 TFs' MACS2 peaks (q < 0.05), chr1-22 + X, blacklist removed. Two variants:
  (i) summit +-250 bp merged (same 165,958 sites); (ii) summit +-1 kb merged (2 kb windows, more reads per test).
- Counts: read 5' ends per site per TF at FULL depth (no thinning).
- Test per site and TF: one-sided binomial, x_TF of n = x_TF + x_other5, p0 = TF's share of the 6 TFs' total reads.
  FC = (x_TF / depth_TF) / (x_other5 / depth_other5). Differential = BH q < 0.05 (per TF, over all sites) and FC > 2.
- Tornado as 13b raw (up to 1,000 per TF, most significant, sorted by our TF's signal; centre = the TF's strongest
  summit in the site, else midpoint; bulk ChIPs + our 6 TFs, +-2 kb, 50 bp, CPM). Outputs
  fig2_tornado_ourdiff_raw_fulldepth (variant i) and fig2_tornado_ourdiff_raw_fulldepth_2kb (variant ii).
- Reported: n per TF, ChIP peak/flank 6x6 and own-block rank (blocks with < 20 sites marked as too few, not ranked),
  fraction of site centres within 250 bp of each ChIP's peaks. Script downstream/fig2_qc/r13c_fulldepth.py.
