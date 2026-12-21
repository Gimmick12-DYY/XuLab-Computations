# Option-2 test (motif-anchored binding) + aggregation checks, 2026-10-27

Jobs: opt2_prep.sbatch (one known motif per TF: HOCOMOCO v12 rank 0, SMARCA1 from v11, 11 Codebook top1 -> panel_motifs.meme,
motif_sources.tsv; element FASTA) -> opt2_fimo.sbatch (FIMO p<1e-4 per TF over elements_final, 0-order element background;
fimo/<TF>.best_p.tsv) -> opt2_analysis.sbatch (opt2_analysis.py). Strata = ATAC density decile x width tertile (30).

Outputs
- motif_coefficients_45tf.tsv: NB GLM per TF, reads ~ strata + log(width) + motif + offset(log reads); the same fit on the pooled
  reads of the other 78 TFs; delta = beta_TF - beta_panel (TF-specific motif enrichment), Wald CI/p, BH q.
- bulk_auroc_option2.tsv: AUROC vs bulk ChIP (7 TFs): ATAC, ATAC x motif, ATAC x motif x coefficient, motif only, B_imp, raw CPM,
  and mean within-ATAC-decile AUROCs.
- pooled_bulk_signal.tsv: within strata, observed/expected reads at bulk-positive elements for the TF and for the panel;
  specific_ratio = TF fold / panel fold; permutation p (labels shuffled within strata, 1000x).

Result
- Motif coefficient: TF-specific enrichment at own motif (q<0.05, delta>0) for 4/45: NRF1 1.28x, NFYA 1.06x, CTCF 1.03x, MAZ 1.03x.
  6 TFs significantly below the panel (FOXC1, MEF2A, MEF2D, FOXK1, DDIT3, ZNF703); 35 null.
- Scoring: ATAC 0.870 median AUROC; ATAC x motif 0.853 (CTCF 0.758 -> 0.844); adding the coefficient 0.857 (coefficients too small to matter).
- Pooled raw signal at bulk peaks: TF-specific excess only for CTCF (1.08x, p=0.001) and NFYA (1.11x, p=0.001); ZNF282 1.03x (p=0.054);
  none for MAZ, ZBTB7A, ZIC2, ZNF777.
- Within ATAC deciles: B_imp median 0.545 (ZNF777 0.675, ZBTB7A 0.62, NFYA 0.59; CTCF 0.40); raw CPM 0.569; ATAC itself 0.664;
  motif alone 0.675; B_lfc 0.481.
