# R2 direct ABC target scores
S(q,g) = sum_e Btilde(q,e) x ABC(e,g) x (1 + kappa Cic_q(e,g)); kappa 1 is primary, kappa 0 the sensitivity arm. Scripts: r2_scores.py, r2_summary.py, r2_modules.py, r2_atacfilter.py.
- per_tf/: all genes per TF. top1000/: each TF direct list (not ATAC-filtered). top1000_marked/ZNF777.tsv: its direct list with low_support marks.
- top1000_modules/: module pooled lists. Module kappa 1 uses the union of the members Cicero links.
- sources/: the 7 specific TF source lists (ZNF777 capped to genes at expected >= 5, source_flag shallow_source).
- sources_atacfiltered/: TF and module sources with the ATAC-only top 1,000 genes removed, for propagation only; counts in sources_atacfiltered_summary.tsv.
- PRC2_core carries the flag not_PRC2_enriched; anything inferred from it keeps the flag.
