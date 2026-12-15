# m85: why the Figure 5 signal is weak (diagnostics, not new link rules)

Written and committed before any number. Inputs are read only. Benchmark is always the all-cell knockdowns (m82, |z| >= 2 unless stated). Never K562. No downloads.
The final lists to compare against: m84 own binding top 1,000 (out/own_top1000) and current ABC top 1,000 (out/current_top1000).

## Step 1. ChIP-seq as ABC activity (m85_abc.py chip)
Same ABC as the own-binding links (m81 E-peak A-own, then m84 top 1,000): same Hi-C contact, same element merging (summit +/- 250 bp, merged; promoters TSS +/- 250 added), same keep rule for promoter elements, share >= 0.02, score = summed share per gene, top 1,000 genes, ties by the largest element activity then at random (seed 20261214), the TF's own gene and untested genes left out.
Only the activity changes.
- Group a, ChIP reads on Longleaf (HEK293, ENCODE alignments; ZNF282 HEK293T ChIP-exo): CTCF ENCFF474ZKB, MAZ ENCFF298ZTU, ZBTB7A ENCFF421CTJ, ZIC2 ENCFF042EMQ, ZNF777 ENCFF859NFR, ZNF282 SRR5197098 + SRR5197099 (markdup). Reads: MAPQ >= 10, not duplicate / secondary / unmapped; read 5' end; activity = reads per million in the element.
  - a1 ChIP elements: ChIP peaks of the same experiment (ENCODE optimal IDR set; CTCF ENCSR000DTW has none, so its conservative set ENCFF288APT; ZNF282 GSM2466516) + promoters; read floor 5 as in our rule.
  - a2 our elements: our own merged elements for that TF, ChIP reads as activity, read floor 5 (only the activity differs from our list).
  - a3 peak strength (as group b), to show how close peak strength gets to reads.
- Group b, peak files only, activity = peak signal value (narrowPeak column 7; ChIP-exo / MACS bed column 5, labelled score), elements = peaks + promoters, an element needs a peak (no read floor). Untreated / wild-type samples only, mean of the per-sample signal scaled to that sample's median, union of peaks:
  EZH2 SRX339949 + SRX4599909 (HEK293); FOXK1 SRX367492 (HEK293); HP1 SRX170376 + SRX170377 (HEK293, HP1a + HP1b); MBD3 SRX19843161 + SRX3114572 (HEK293 / HEK293T, labelled per sample); MLX SRX20729530 + SRX20729531 (HEK293 WT); PCGF6 SRX113585 (HEK293, tagged); RBPJ SRX15903465 (HEK293 CUT&Tag); RELA SRX2255898 + SRX4894935 (HEK293 untreated); SETDB1 ENCFF812YDP (HEK293); WIZ SRX738356; ZNF143 SRX159130 (HEK293T); ZNF644 SRX738355; ZNF768 ENCFF713BAD (HEK293); ZNF79 GSM2466669 (HEK293T ChIP-exo, score).
- Per TF, side by side for ChIP-ABC / own / current: list size, in both, precision %, recall %, % changed linked vs same-size plain random genes not on the list (median of 1,000 draws, one-sided p), genes shared by the ChIP list and our list (and with current).
- Swap test among the ChIP TFs only (each variant): real hits over the mean hits with lists permuted among those TFs, 10,000 permutations, one-sided p.

## Step 2. Bulk single-TF knockdowns in HEK293 / HEK293T (m85_bulk.py)
Usable datasets (cell line checked in GEO / KnockTF):
- ZNF507, CRISPR/Cas9 knockout, HEK293, GSE172285, 2 vs 2 wild type. Targets: DESeq2-style test is not used; edgeR / DESeq2 are not installed, so: counts to CPM, genes with CPM >= 1 in at least 2 samples, Welch t on log2(CPM + 1) and Benjamini-Hochberg; target = |log2FC| >= 0.58 and padj < 0.05. If fewer than 50 genes pass, also report |log2FC| >= 1 with no p filter (stated as such).
- RELA, siRNA, HEK293, GSE1676 (KnockTF DataSet_01_30, microarray, 7,446 genes measured). Target = |log2FC| >= 0.58 and corrected p < 0.05 as given by KnockTF; if fewer than 50 pass, the KnockTF up_down call is used and said.
Not usable, with reason: EZH2 GSE214777 (all 12 samples carry the EZH2 shRNA, no control without it). SMARCA1 GSE220741 (HEK293T shRNA / Cas13 / Csm, one sample each) is not on Longleaf; needs the owner's typed yes to fetch.
Per TF: targets, base rate (targets / genes measured and tested in both), precision / recall / linked vs random for own top 1,000, current top 1,000, ChIP-ABC where it exists (RELA). Gene universe = genes measured in the bulk data and tested in m82.
Gold standard against itself: overlap of bulk targets with Perturb-seq targets (|z| 2 and 3): shared genes, Fisher odds ratio, Spearman of bulk log2FC with Perturb-seq z over all shared genes, direction agreement among genes that are targets in both.

## Step 3, check A. Gold standard side (m85_halves.py, m85_quality.py)
A1 Reproducible targets: all cells, the m78 code (same reading, z, units). 20 random half splits of each knockdown's cells (control halves as m78). In a split, a gene is a target when |z| >= 2 in both halves with the same sign; noise estimate = same count with opposite signs. Reproducible target = target in at least 10 of 20 splits. Report targets per TF and pooled, base rate, precision, recall, real / swapped (10,000 permutations among the 77 TFs), linked vs same-size random (% reproducible), for own and current top 1,000.
A2 Stage 1 numbers in thirds of TFs by (i) genes at |z| 2, (ii) split-half r (m78 half_full|all diagonal), (iii) on-target knockdown (m78 own_gene_fold, all cells; lower = stronger). Per third: precision, base, linked minus random (% changed), real / swapped.
A3 Per-TF table: genes at |z| 2, times chance (m78 chance|all, mean count), split-half r, on-target fold, own reads, own peaks, FRiP (own fragments in own peaks / all own fragments), linked % changed, random % changed, gap. Spearman of the gap with each column (with p).

## Step 4, check B2. Depth (m85_abc.py thin)
The 10 TFs with the most own reads. Fragments thinned at random to 50 % and 25 % (3 draws each, seeds 1 to 3); peaks and elements are not re-called (the same merged elements), so this tests activity and the read floor only. Rebuild the own top 1,000 and report precision and linked minus random per TF and pooled, against the full-depth list.

## Outputs
out/ (xlsx and npz), plots/ later if asked. Plain-text numbers go to the coordinator per step.

## Amendment 1 (2026-12-15, after the step 1 numbers): why do the ChIP lists and our lists share so few genes?
Seen in step 1: for the 6 TFs with ChIP reads the two top-1,000 lists share about as many genes as chance (1,000 x 1,000 / tested genes). Two explanations: the binding data disagree, or the ranking (summed share, which is relative within a gene) drops the agreement. Diagnostic only, no new link rule. m85_agree.py, 6 TFs with reads, every ChIP set against every one of the 6 own data sets (matched TF vs the 5 others):
1. Peaks: share of our peaks that overlap a ChIP peak, and the same for promoters-excluded peaks.
2. Reads in our merged elements of that TF: Spearman of own reads with ChIP reads, all elements and distal (non-promoter) elements.
3. Genes: shared genes of the top 1,000 by summed share (the present rule), and of the top 1,000 by the un-normalised sum of activity x contact; with the number expected by chance.
4. How many linked elements the top-1,000 genes have against all linked genes, under both rankings.
5. Exploratory: precision of the own and ChIP lists under the un-normalised ranking (|z| >= 2), beside the present rule and same-size random. Described as exploratory, seen after step 1.

## Amendment 2 (2026-12-15): two ChIP peak files were in hg19
GSM2466516 (ZNF282) has 77 peaks beyond the hg38 chromosome ends; GSM2466669 (ZNF79, 70 peaks) comes from the same series and pipeline. Both were read as hg38 in steps 1 and amendment 1. The ZNF282 reads are our own hg38 alignment and are fine.
Redo (m85_hg38_fix.py, output out/hg38_fix, old files kept): ZNF282 peaks called with MACS2 from the two hg38 read files (MAPQ 10, no duplicates, q 0.01, extsize 100); ZNF79 left out; chip and agreement steps rerun with the same code.

## Amendment 3 (2026-12-15): genome version of every ChIP input
Every peak and read file of the ChIP-seq ABC, m85_build_check.py. Evidence per file: repository record (ENCODE assembly, ChIP-Atlas folder, GEO processing text), read-file header (chr1 length), peaks past the hg38 and past the hg19 chromosome ends, peaks in hg38 gaps, the mitochondrial-copy artefact on chr1 (hg38 628-635 kb, hg19 563-571 kb), and the share in HEK293T ATAC peaks read as hg38 against after hg19 -> hg38 conversion (coordinate blocks from the Ensembl REST map service). A file counts as hg38 only with positive evidence. Files found in hg19 are called again or converted and the TF is rerun.
