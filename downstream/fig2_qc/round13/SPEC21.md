# Round 21: CpG-matched motif deviation and motif-anchored tornado (add-on; existing outputs unchanged)

Follows round 20 B, which found ZIC2 and MAZ specific by motif deviation. MBD3 and MTF2 scored as high as ZIC2 on the ZIC2 motif.

## 1. Motif deviation with the background also matched on CpG o/e
- Same as round 20 B: HEK293T ATAC union peaks (+-250 bp), HOCOMOCO v11 hits (FIMO p<1e-5), per-cell deduplicated reads, 79-TF expectation.
- Background schemes:
  - `gc_atac`: GC x ATAC deciles, the round 20 scheme rerun for reference.
  - `gc_cpg_atac`: GC x CpG o/e x ATAC quintiles (125 bins), the main scheme.
- Reported per scheme:
  - matching balance;
  - pseudobulk z for 79 TFs x 5 motifs;
  - own-TF rank among the 79;
  - top 5 TFs per motif (are MBD3/MTF2 still there?);
  - 5x5 and no-CTCF 4x4 permutation p;
  - per-cell mean z with 95% CI.

## 2. Motif-anchored tornado
- Rows:
  - HEK293T ATAC union peaks with a hit for exactly one of the 5 motifs;
  - centred on the best hit;
  - top 1,000 per motif by FIMO score;
  - plus 1,000 random peaks with none of the 5 motifs (control block).
- Ours: log2(TF / 78-TF pool), per-cell deduplicated reads, +-2 kb in 50 bp bins.
- Score and test:
  - R17 centre-flank score minus pool;
  - own-block rank;
  - bootstrap own-first (1,000 resamples);
  - 5x5 and no-CTCF p.
- Bulk tracks:
  - log2 ChIP/input, built from BAMs as in r17b;
  - ZNF282 has no input, so it is shown as ChIP CPM;
  - ChIP centre-flank per block is reported.
- Renders: `fig2_r21_motif_tornado(_agg)`, `fig2_r21_motifdev_cpg(_percell)`.

Script: `downstream/fig2_qc/r21_motif.py`. It uses a private temp file.
