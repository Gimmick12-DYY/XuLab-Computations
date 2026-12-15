# Round 26 (user 2026-12-14 21:49Z "keep trying other ideas"). Written and committed before any number. Our RAW data; round 11 ChIP DESeq2 sites, no overlap with our peaks.
Common: our signal = 5' ends, centre +-100 bp, flank 1-2 kb, score = log2((centre+.5)/(flank+.5)) minus the same for the other 78 TFs pooled.
A (r26a_cells.py). Same 5,585 rows as r25b (top 1,000 by LFC per ChIP), only the counting changes:
   reads  = as r25b (must reproduce p .0028 / .0167)
   cells  = MAIN: a cell counts once per site in the centre and once per site in the flank (own TF and pool alike)
   cells_filtered = cells, after dropping in each of the 79 TFs (1) the top 1% of cells by total reads and (2) bursty cells: >=5 reads
     within +-2 kb of the 5,585 rows and more than half of those reads at their top 2 rows
   Readouts: own-first (1,000 site bootstraps), diagonal permutation p with/without CTCF; per TF own block minus mean of other 5, p = 1,000
   shuffles of site labels, also the mean of the 5 TFs without CTCF.
B (r26b_slope.py). All round 11 hits per ChIP j (padj<.05, LFC>1, own summit; a site may serve two ChIPs), 5 quintiles by ChIP j LFC.
   Signal of our TF i pooled per quintile (score above), slope = least squares on quintile 1..5. 6x6 slopes (rows = our TF, cols = ChIP).
   MAIN: reads; diagonal permutation p (mean diagonal minus mean off-diagonal, all column orders) with/without CTCF; own rank per row; 95% CI and
   own-first from 1,000 site bootstraps within quintile. Secondary: cells counted once, and slope / bootstrap SE.
Reading rule: 2 main tests (A cells, B reads). A pass = p without CTCF < .025 (two tests) AND at least 2 TFs other than CTCF with own effect p < .05 (A) or
   own slope CI above 0 and own slope ranked first (B). Anything else is reported as not specific beyond CTCF. Many earlier rounds used the same sites, so a pass
   still needs a check on held-out sites (ranks 1,001+ by LFC) before it is used.
Held-out check for A (written 2026-12-15 after A met the rule at the edge: p without CTCF .0167, ZNF777 .037, ZIC2 .04995; filtered .092). r26c_heldout.py: ranks
1,001-2,000 by LFC for the 4 ChIPs that have them (CTCF, MAZ, ZIC2, ZNF282); ZBTB7A (893 sites) and ZNF777 (692) cannot be checked. Rows overlapping an
A row (summits within 2 kb) are dropped. Counting = cells. Test = own block minus mean of the other 3, 1,000 shuffles of site labels: mean of MAZ, ZIC2,
ZNF282 (main, p < .05) and ZIC2 alone. Also shown: reads, cells filtered is not repeated. No further versions.
