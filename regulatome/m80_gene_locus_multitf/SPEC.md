# m80: multi-TF gene locus browser (draft example panels for the last figure)

Asked by Yuyang, 2026-12-14 (one gene of interest, several TFs, one arc row per model layer; examples for the PI). Run number m80: m78 and m79 were taken the same day. Written and committed before any candidate gene was looked at. Example panels, descriptive; not a test of the model. Cells are HEK293T.

## Inputs (all existing, hg38)
- TF reads: /vast/.../TAGATG-293T/bigwig/fragment/TF.<TF>.bed.gz, raw, 5-prime ends (start on +, end - 1 on -), CPM = per million rows of that TF. Not imputed.
- Peaks: lab MACS2 narrowPeak, q <= 0.05; summit = start + column 10; peak signal = column 7.
- Stage 1 links: summit in an ABC-linked element of the gene (m2c, ABC >= 0.02, self-promoter included) or within 10 kb of its TSS. m38 / m57 code. Check: 183,470 links for the 63 knockdown TFs over the 11,228-gene universe. The same rule is applied to all 79 TFs.
- Coordinated binding: first-step Cicero pairs of one TF (cobinding/work/ourrun_k50/<TF>; RBBP4: RBBP4_sweep_k50_i10000_s555), q <= 0.05, the two peaks > 25 kb apart (midpoints). TFs without a pair file have no arcs.
- TF pairs: complex_screen/candidates_frozen_v2 (candidates_frozen_v2.tsv: 1,198 candidates with best_pct >= .75 and the 38 known pairs the same file marks). Co-occupied element = both TFs have a summit in the same ABC element.
- ATAC: HEK293T OmniATAC merged Tn5 ends. ChromHMM 18-state hg38 HEK293T (data/HEK293T_chromHMM18.bed.gz). Genes: GENCODE v46 basic, Ensembl canonical transcript, protein-coding.
- Knockdown: X-Atlas/Orion HEK293T, z_top25 (m23), responder |z| >= 2, own gene removed. Split halves: m75 response_halves.npz (20 random splits, cells and control cells both split).

## Gene selection rule
1. Gene in the 11,228-gene universe; not RPL* / RPS*.
2. n_linked = TFs (of 79) with a Stage 1 link; >= 8.
3. Shown TFs = the linked TFs ranked by the strongest linking peak signal, at most 12.
4. A supporting TF = linked, |z| >= 2 for this gene, and the sign of z in BOTH halves equals the sign of the full z in >= 18 of the 20 splits. At least one supporting TF must be among the shown TFs.
5. TF-specific set from m75 (already run): own-TF Spearman between reads within +-10 kb of the TSS and signed z below the swapped-TF mean, swap p < 0.05 = NRF1, CHAMP1. Order of preference: NRF1 is a shown supporting TF; else CHAMP1; else any other TF.
6. Window = TSS, gene body and all linked summits of the shown TFs, + 5 % each side, at least 40 kb; if longer than 150 kb, the 150 kb window holding the TSS with the most linked summits of the shown TFs. Links outside the window are counted, not drawn.
7. Every layer must have something to draw: >= 1 coordinated-binding arc of a shown TF with both ends in the window, and >= 1 TF pair of two shown TFs at an element in the window that is linked to the gene.
8. Rank: preference group (5), then number of linked TFs with |z| >= 2, then n_linked, then gene name. Top 3 are drawn. No hand picking; a change after looking is written as an amendment.

out/candidates_top30.tsv = top 30 that pass 1-7; out/candidates_before_layer_filter.tsv = top 30 that pass 1-5.

Reported beside each gene, not used for ranking:
- share of linked TFs with |z| >= 2 against the share of unlinked TFs with |z| >= 2 at the same gene, one-sided hypergeometric p (63 knockdown TFs). If the two shares are alike, the knockdown row is not evidence that the links are right, and the report says so.
- share of linked summits that lie in an exon and > 1 kb from any TSS (known risk of RNA-derived signal at highly expressed genes).

## Figure (one per gene, 183 mm wide)
1. Scale bar, coordinates, gene model (target gene bold).
2. One row per shown TF: raw read coverage (CPM per bin), own y-scale with the maximum printed, summit ticks. One colour per TF, the same in every row.
3. ATAC (grey), ChromHMM bar.
4. Arc rows with a dark label box: "Stage 1 links" (summit to TSS, TF colour), "Coordinated binding" (peak to peak, TF colour), "TF pairs" (two-colour marks at the co-occupied element; known pairs outlined).
5. Right: 1 kb zoom on the linked element in the window with summits of the most shown TFs (ties: higher summed signal), centred on the median summit: coverage, summit ticks, and the best hit (FIMO p < 1e-4) of the TF's own known motif (complex_screen/pair_motif_composite/db/known.meme, name match). TFs without a motif in the database, or without a hit, get no box.
6. Strip beside the TF rows: z_top25 for this gene, |z| >= 2 marked; "no KD data" in grey.
Arcs mean "bound and linked", never "regulates".

## Outputs
out/*.tsv, plots/<gene>.{pdf,svg,png}; Mac Figure5/gene_locus_multiTF/. Scripts m80_select.py, m80_extract.py, m80_plot.py, run_*.sbatch.

# Amendment 1 (2026-12-14, after seeing the candidate table of job 13217094, before any figure): a second, less generic set
The rule above puts AP2S1, TUBB4B and PSMA4 first. They stay set A. But 42 %, 57 % and 64 % of the knockdowns of UNLINKED TFs also move these genes (all pairs: 8.8 %), so their knockdown strip says little about the links, and 65 % of the linked summits at TUBB4B lie in exons.
Set B = the same rule and the same ranking with two added filters: at most 10 % of unlinked TFs have |z| >= 2 for the gene, and at most 20 % of the linked summits are exonic (> 1 kb from a TSS). Top 3.
Set B is post hoc: the filters were chosen after the table was seen. The share of linked TFs that respond is not a test in either set, because the rule itself requires a linked responder. No claim of validation is made from these panels.
Split-half note: for |z| >= 2 the two halves agree in sign almost by construction (they add up to the full z), so "20/20" is a stability check, not a replicate.
