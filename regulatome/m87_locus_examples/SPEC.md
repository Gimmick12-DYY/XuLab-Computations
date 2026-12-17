# m87: picked examples, one TF at an enhancer linked to a gene that responds to its knockdown (2026-12-17, written before any number)

Asked by Yuyang (2026-12-17): more examples like the chr19 super-enhancer plot, with clear evidence of one TF binding an enhancer and the gene promoter it regulates.
These are picked examples, not a test. The links as a whole hit responding genes no more often than random genes of the same expression (about 1.0x, m84).

## Screen (m87_screen.py)
- Links: all own-binding links, uncut (m84_redo/out/own/links.tsv.gz: 5 own reads or more, share >= 0.02). Knockdown: all cells, guide pairs pooled, |z| >= 2.5, 77 TFs.
- Site: a called peak of the TF itself; middle more than 5 kb from every gene start (RefSeq Select, GENCODE starts of the ABC gene list); HEK293T ChromHMM enhancer state at the middle (EnhA1, EnhA2, EnhG1, EnhG2, EnhWk; not bivalent); not in the ENCODE blacklist v2. Gene start of the link within 5 kb of the RefSeq Select start.
- Clear binding: 10 own reads or more, and reads per million at least 2x the median of the other TFs at the same site.
- Flags: coordinated binding edge of the same TF between the site and the gene start (within 5 kb, the rule of the chr19 plot), any distance over 25 kb; that edge on a Hi-C loop (Peakachu, 30 kb, the rule of Figure 3); a Hi-C loop straight between site and gene start (10 kb).
- Order: same-TF edge on a loop, then same-TF edge or direct loop, then the rest; inside each group own reads x |z|. One row per TF and gene (the site with the most own reads).
- Also shown: how many of the 77 knockdowns move the gene, FDR of the response (pooled control draws), fold change, ATAC peak at the site.
- Chance: the same count after exchanging the knockdown rows between TFs, 1,000 times.
- Output: top 20 table; top 5 drawn, at most one per TF.
