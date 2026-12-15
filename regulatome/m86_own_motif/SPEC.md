# m86: does each TF's own motif show up in its own binding peaks?

Written and committed before any number. Diagnostic only: no link rule and no TF list changes on this basis. Inputs are read only, no downloads, never K562.
Earlier answer (motif_analysis/denovo_macs2, 2026-10): 49 TFs with a database motif, own-motif AUROC 0.44-0.55 against open chromatin, bulk CTCF 0.72. This adds plain motif shares, four peak sets and centring.

## Motif per TF (chosen by rule, before looking)
- Library: motif_analysis/cache/motifdb/merged_human_motifs.meme (HOCOMOCO v12 core, JASPAR 2024, Codebook).
- One motif per TF: HOCOMOCO v12 primary (.0.), else JASPAR (first single-TF entry), else Codebook, else another HOCOMOCO entry.
- Family motif where no own motif exists: NEUROD4 by NEUROD1 (JASPAR MA1109.2); THAP6 by THAP1 (HOCOMOCO), weak, because THAP domains differ in what they read.
- STAG2 has no motif of its own; the CTCF motif (cohesin partner) is shown as "partner" and is left out of all counts.
- All other TFs: no known motif, listed as such.

## Peak sets (TF.<T>_peaks.narrowPeak, MACS2, chr1-22 and X, hg38 blacklist removed, point = summit)
q <= 0.05; q <= 0.01; top 1,000 and top 500 of all called peaks by signal value (column 7, ties by p value).
Reference rows: the ChIP-seq peak sets of m85 group a (CTCF, MAZ, ZBTB7A, ZIC2, ZNF777, ZNF282; all, top 1,000, top 500 by signal) and the bulk CTCF set (data/CTCF_majority2of3.bed, centres).

## Test
- Hits: FIMO p <= 1e-4, both strands, uniform letter frequencies. A peak has the motif when a hit centre lies within 50 bp of the summit.
- Background: HEK293T ATAC peaks (data/HEK293T_ATAC_union3.bed.gz), same window (centre +/- 50 bp, so width is equal), not overlapping the tested peaks, matched on GC of the window in 2 % bins: background share = ATAC share per bin, weighted by the peaks' own GC. Bins with under 20 ATAC peaks use the nearest filled bin.
- Ratio = share / background share; two-sided z test with the variance of both sides; Benjamini-Hochberg over TFs with a motif, within a peak set. "Enriched" = ratio > 1 and q < 0.05; the number at ratio >= 1.2 is also given.
- Centring: hits per bp within 20 bp over hits per bp at 20-100 bp, in peaks and in ATAC; 1 = flat. Median distance of the nearest hit within 100 bp (flat = about 50).
- Side column, not a filter: the same motif in the other TFs' peaks, same set: median and range of the share, and the rank of the TF's own ratio among all TFs' ratios.
- Table also carries own reads, share of reads in peaks (q <= 0.05), peaks at q 0.05 and 0.01, and for the six ChIP TFs the overlap with their own and the other five ChIP sets (m85 chip_agreement).

## Amendment 1 (before any number)
The ZNF282 ChIP-exo peak file (GSM2466516) turned out to be in hg19 coordinates (77 peaks beyond the hg38 chromosome ends), so it is left out of the reference rows. Every peak set is now checked against the hg38 chromosome ends.
