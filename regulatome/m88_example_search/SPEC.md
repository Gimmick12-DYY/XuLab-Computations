# m88: genome-wide search for TF -> enhancer -> gene examples (2026-12-19, written before any number)

Yuyang (2026-12-20 01:17Z): no detailed plots, they will write the plot code; "your primary goal is to search upon the whole genome and find the examples for me to contain in the later figures". Output: a ranked list and a simple sketch. Picked examples, not a test. Follows m87, which needed 10 reads and used the older links.

## Links searched (77 TFs, all tested genes)
- A. Current rule (m84): own peaks q < 0.05, binding x H3K27ac (H3K27me3 for the 7 repressors) x contact, 100 kb, share >= 0.02.
- B. Longer links: the uncut own-binding links of m84_redo/out/own (share >= 0.02), 100 kb to 1 Mb, only when a Hi-C loop joins the site and the gene start (anchors + 5 kb).
- C. The same rule A with the ChIP-seq peaks of the 19 TFs that have them, only where our own data also has 5 reads or more in the site.
## Needed
Site in a ChromHMM enhancer state (not bivalent), in an ATAC peak, over 2 kb from any gene start and over 5 kb from the start of the target, outside the blacklist, under half of the own reads in exons. Response |z| >= 2.5 and FDR < 10 %. Link gene start within 5 kb of RefSeq Select.
## Support, one point each
1 ChIP-seq summit of the same TF within 500 bp of the site; 2 Hi-C loop site to gene start (anchors + 5 kb); 3 coordinated binding edge or Cicero edge of the same TF (5 kb); 4 ten own reads or more and 2x the median of the other TFs; 5 the gene is the strongest link of the site; 6 no own peak at the promoter of the gene; 7 at most 5 of 77 knockdowns move the gene; 8 fold change of 15 % or more.
Order: points, then |z|. A super-enhancer (SEdb) is shown, no point.
## Chance
Same count after exchanging the knockdown rows between TFs, 1,000 times: all needed filters, and with ChIP-seq, with a loop, with an edge.
## Second list
Enhancer and gene pairs where two or more TFs pass, with the direction of each.

## Rerun on the main link rule of 2026-12-20 (written before any number)
Yuyang, 2026-12-22: "try again on my linking". Links now: own peaks (ChIP-seq re-called p < 1e-5 and q < 1e-2 for 19 TFs, ours q < 0.05 for 77, imputed unmasked q < 0.05 for 76), sqrt(peak strength x H3K27ac; H3K27me3 for the 7 repressors) x Hi-C value, 100 kb, share 0.02, Hi-C value at least 1.5 times typical beyond the neighbouring 5 kb bin (m84_contact_rules.py). Link table rebuilt per peak and gene (m88_links_c15.py), checked against the saved TF-gene lists. No long-link set. Same filters, points, chance test and checks as before; output in out/c15.
