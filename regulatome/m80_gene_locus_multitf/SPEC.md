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

# Amendment 2 (2026-12-14, written and committed before any candidate gene of the new inputs was looked at): new links, new benchmark
User (2026-12-14 20:20Z): "Yes when we have the new ABC modeling links and the new knockdown standards, let's regerate the whole stuff, you may delete the old ones then". The links were chosen at 22:21Z. Everything above that is not changed here stays. Already known when this was written: the number of TFs linked to XRCC6 (50) and AP2S1 (54) and the XRCC6 link rows, read to learn the table format; no knockdown value of any gene.

## Inputs replaced
- Stage 1 links: m84_redo/out/own/links.tsv.gz (per-TF ABC on the TF's own reads, share >= 0.02, >= 5 own reads, no 10 kb rule; 78 TFs, 1,030,220 element-gene links). No re-derivation here.
- Knockdown: m82 all-cell z (77 TFs; own gene removed); responder |z| >= 2.
- Split halves: none exist for the all-cell z. split_v2.tsv divides the TFs into development and held-out; it does not divide cells. The same-sign-in-both-halves condition is therefore dropped, not replaced. (On z_top25 it was true almost by construction.)
- Responses of held-out TFs are used for picking examples. These panels are illustrations; no score is computed from them.

## Gene selection (replaces rules 2-5 and 8, and sets A and B)
1. 11,228-gene universe, not RPL* / RPS* / RPLP* / RPSA.
2. n_linked >= 8 TFs.
3. At most 10 % of the knockdowns of TFs NOT linked to the gene have |z| >= 2. A TF with no link at all counts as not linked.
4. At most 20 % of the linked elements are exonic (element middle in an exon and > 1 kb from any TSS).
5. Rank: number of linked TFs with |z| >= 2; then linked minus unlinked responding fraction; then n_linked; then name.
6. Shown TFs: at most 12 linked TFs, by own reads at the gene = own reads summed over the TF's linked elements with the middle within 75 kb of the TSS (ties by name).
7. As in round 1: at least one responder among the shown TFs, at least one coordinated binding arc of a shown TF inside the window, at least one TF pair of two shown TFs on overlapping linked elements inside the window, and here at least one Stage 1 arc (a linked element that is not the gene's own promoter) inside the window.
Top 3 are drawn. XRCC6 and AP2S1 are always drawn, whatever their rank or filters, and marked as carried over. No hand picking.
The linked responder count goes up with n_linked by chance, and rule 3 caps the unlinked share, so "linked responds more than unlinked" at a picked gene is partly made by the rule. The share over all genes is printed as the reference, and the one-sided hypergeometric p is given without correction.

## Window
Gene body, TSS and, for each shown TF, its 5 largest-share distal elements within 145 kb of the TSS, + 5 % each side, at least 40 kb. If longer than 150 kb: the 150 kb window holding the TSS with the most of these elements. Elements outside are counted, not drawn.

## Figure changes
- Row "Stage 1 links (per-TF ABC)": arcs from element middle to the gene's TSS, at most 5 per TF (largest share, inside the window), line width by share. The own promoter element has no length as an arc and is not drawn as one.
- Row "TF pairs": one line per pair, at most 6 pairs (largest best_pct), label "TF1-TF2" at the left, two dots in the TF colours joined by a grey bar at each shared element (linked elements of both TFs overlap). Known pairs outlined.
- Strip "Perturb-seq z (all cells)".
- Zoom: overlapping linked elements of the shown TFs merged; the one with the most shown TFs (ties: more own reads), centred on the median summit in it.
- File names: plots/<gene>.{pdf,svg,png}. They replace setA_* and setB_*.
Outputs: out/candidates_top30.tsv, candidates_all.tsv, candidate_genes.xlsx (overwritten).

# Amendment 3 (2026-12-14, after looking at the first renders of Amendment 2; layout only, selection and ranking untouched)
- 2 kb of margin added on both sides of the drawn window. Links, arcs and pairs are those of the window of Amendment 2.
- Read rows: when the highest bin is more than 3 times the highest bin outside +-2.5 kb of it, the row scale stops at 1.3 times that second value and the taller peak is cut, with a white gap and its own maximum printed at the peak. The zoom keeps the row scale (its own maximum if larger).
- Scale numbers moved left of the tracks. Neighbour genes with less than 1 kb of their body in the window are not drawn.
- Shared elements of one pair closer than 2 kb get one mark.

# Amendment 4 (2026-12-14, written and committed before any gene was looked at on this table): final link table
User decision 22:35Z: Stage 1 = the top 1,000 genes per TF by summed ABC share. This came after the selection and the first renders on the unfiltered table (Amendment 2: NTHL1, RBM33, RBFOX2; not used further). The jobs running on that table were cancelled.
- Stage 1 links: m84_redo/out/own_top1000/links.tsv.gz (78 TFs, 66,702 TF-gene pairs, 143,080 element-gene links, 10,723 genes). "Linked" = in this table. A TF whose link to a gene fell below rank 1,000 now counts as not linked.
- Rules 1-7 and the ranking of Amendment 2 are unchanged. If fewer than 3 genes pass with n_linked >= 8, the bar is lowered one TF at a time until 3 pass, and the value used is printed.
- Window: distal elements of the shown TFs within 145 kb, all of them (no share cut). Arcs: every linked distal element inside the window, at most 8 per TF (most own reads) for readability; line width by own reads, not by share, because a share near 1 can come from an element with 10 reads.
- A carried-over gene (XRCC6, AP2S1) that has no arc or pair in the window keeps the row, empty.

# Amendment 5 (2026-12-14, after looking at the renders of Amendment 4): gene model and layout
- The link tables use one TSS per gene (ABC gene list), which is not always the Ensembl canonical one (B9D1: about 15 kb apart). The target gene is now drawn, and its body enters the window, with the canonical transcript if that starts within 1 kb of the link TSS, else with the protein-coding transcript that starts nearest to it (ties: the longest). Filters and ranking are not changed; the window of such a gene can change, and with it rule 7.
- Stage 1 arcs thinner, thick ones drawn first, with a width key. The number at a cut peak goes to the emptier side.
