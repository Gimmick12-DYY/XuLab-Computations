# m81: TF-specific ABC, with each TF's own binding as the activity (spec, 2026-12-14, written before any number)

User (2026-12-14, project chat): "For the ABC modeling, during my discussion with my PI I have this question: are we still using the ATAC-seq data? instead we should replace it with our actual binding data right?"; "Yes I think that will be something we really need". (Called m80 in the request; that number was taken.)
The current map (m2c) has ATAC peaks as elements and sqrt(ATAC x H3K27ac) as activity; the TF only decides which elements count. Here the TF's own reads are the activity. The Stage 1 link rule is not replaced; this is a candidate for the user to decide on.

## Build, per TF (79 built, 63 with a knockdown tested)
Contact: the m2c value for every element-gene pair, with the ABC code's own functions: 5 kb ICE Hi-C, up to 5 Mb, diagonal replaced by the larger neighbour, power-law scaling and pseudocount, power law for genes whose promoter has no Hi-C. Same gene and TSS table; 11,228 genes.
Elements: E-atac = the m2c elements. E-peak = the TF's lab MACS2 peaks (q <= 0.05), summit +/- 250 bp, plus TSS +/- 250 bp of every gene, overlapping ones merged (as m2c); the 7 TFs without peaks have promoter elements only. E-bin = 5 kb bins.
Activity: A-own = the TF's raw fragment 5-prime ends in the element, per million. A-ownK27 = sqrt(A-own x H3K27ac), H3K27ac = the m2c normalised value for E-atac and reads per million from the same file for E-peak and E-bin. A-ref = the m2c activity.
Scores: N = A x C; share = N / sum of N over the gene's elements within 5 Mb. The m2c code sets the share of a gene's own promoter to 1; the TF-ABC share does not. Gene score S-sum = sum of N; also S-max = largest share.
Lists: (i) the N genes with the largest S-sum, N = the TF's Stage 1 list size (7 TFs without Stage 1 links: the median N); (ii) genes with an element with share >= 0.02 and own reads >= 2, 5 or 10; side table for 0.01 and 0.05.
References: Stage 1 links, summed ABC of the linked elements (m74), raw reads within 10 kb and 50 kb (m75), the read scores also as top-N lists.
Check before use: A-ref with E-atac must give back the m2c scores (>= 0.02 links identical, largest difference < 0.001) and, with the TF overlay and 10 kb rule, the Stage 1 links.

## Tests (z_top25, benchmark unchanged)
1. Lists: genes per TF, precision, recall, base rate at |z| >= 2 and >= 3 for the 56 TFs with Stage 1 links (like for like), all 63, dev, test, broad 8, the 7 without peaks; observed in-both / mean of 1,000 margin-kept swaps between TFs (m69 B2) with one-sided p.
2. Per-TF Spearman of the gene score with signed z and |z| (all tested genes): median, median with the other TFs' z (10,000 draws of one other TF per TF: mean, 2.5-97.5 %, two-sided p); ceiling = square root of the Spearman-Brown split-half of z (perfect score of a noise-free binding).
3. Score x z matrix, plain correlations, 63 x 63: diagonal, off-diagonal, own first / top 5, permutation p (10,000).
4. Per TF: Stage 1 and TF-ABC precision at the same list size, rho own and with the other TFs.
5. Jaccard of the top-N list with Stage 1; promoter share of S-sum; distance of the links.
Best version, fixed now: largest (median rho with |z| - the same with the other TFs' z); within 0.001 the larger swap ratio. All versions are reported. The best of 6 on the same TFs is optimistic, so its dev and test values are shown separately. "Better than the current ABC" is said only if the best version has a higher swap ratio at the same list size AND a larger own - others gap in the matrix (signed z), both also on the test TFs; otherwise say what did and did not improve.

## Second part, run after the main result: split by ATAC overlap
User: "having binding signals from low accessibility regions would help a lot on improving the binding signal scarcity issue in the field". Wording: low-accessibility, never "closed".
Label E-peak and E-bin elements as inside ATAC (>= 1 bp of data/HEK293T_ATAC_union3.bed.gz) or low-accessibility; promoter flag kept apart. Counts per TF and pooled: elements, own reads, N, share of S-sum from each part, genes linked only through low-accessibility elements (no inside-ATAC element with reads >= the floor). Tests 1-3 with S-sum from each part alone (and normalised within the part for the share lists), the same list sizes; gain of both over inside ATAC only; per-TF table with the broad 8 and the 7 TFs without peaks apart and the fraction of reads outside ATAC. Reference for the low-accessibility part: the same number of reads on random low-accessibility elements matched for distance to the nearest TSS, 10 draws.

## Amendment 1 (2026-12-14, before any number of this run)
m78 found that the split-half correlation between DIFFERENT knockdowns is 0.19 with the top 25 % cells by sgRNA and 0.00 with all cells or a random 25 %. A score can therefore match the top-25 % z through a signature shared by all knockdowns. Tests 1-5 are repeated with the all-cell z of m78 (same 63 TFs) as a side table. The main tables, the best-version rule and the "better than the current ABC" rule stay on the top 25 % benchmark.

## Amendment 2 (2026-12-14, before any number of this run): all-cell benchmark is the main table
Decision in the project chat (2026-12-14 20:07Z): the benchmark is the all-cell z (m82; 77 TFs, split_v2). The all-cell tests are now the main comparison, and the best-version rule and the "better than the current ABC" rule are applied there, on all 77 TFs, with the same definitions; test = held-out TFs of split_v2. The 63 earlier TFs are shown as a subset. The top 25 % tests become the side table. Groups: broad 10, and the TFs without Stage 1 links.

## Amendment 3 (2026-12-14, before any test number): other genes' promoters in the share lists
The first build gave back every m2c link with the same score (largest difference 5e-7), but also kept elements that are the promoter of another gene. The m2c code leaves those out of its link list (they stay in the denominator). The check and the share lists of E-atac and E-peak now do the same; 5 kb bins are not promoter elements and are not filtered. S-sum and the top-N lists are unchanged.

## Amendment 4 (2026-12-14, before any of its numbers): denoised ATAC activity
User, 2026-12-14 20:33Z: "for the activity of ABC modeling we don't use the ATAC-seq peaks, but instead we use denoised ATAC-seq signals, basically we remove the background noise of the ATAC-seq data and then use that as our activity, theoretically this should have more than the original ATAC-seq peaks". Added setting; the first comparison (all other sections) is not changed or delayed.
- Reads: Tn5 cut sites of all three HEK293T ATAC datasets behind the union3 peaks, pooled: the OmniATAC tagAlign used by the current ABC (4 replicates), GSE152177 and GSE283384 (pooled bam files; +4 / -5 shift). chr1-22, X, Y.
- Track: macs2 callpeak -B --SPMR --nomodel --shift -75 --extsize 150 --keep-dup all (same as the existing peak calls), then bdgcmp. DN-sub = pileup minus local lambda, negative = 0. DN-fe = fold enrichment minus 1, negative = 0 (fold enrichment itself is about 1 in background, so it needs the 1 taken off to be background-free). Both tracks are above 0 at the same places. Signal in the ABC blacklist = 0.
- Elements: E-dn = runs of signal above 0, joined within 200 bp, at least 150 bp, plus TSS +/- 250 bp promoters; E-dnbin = 5 kb bins with signal above 0.
- Activity: signal summed over the element / 150. A-dn; A-dnK27 = sqrt(dn x H3K27ac reads per million); A-ownxdn = sqrt(TF own reads per million x dn). Two tracks x two element sets x three activities = 12 versions. Contact, share, gene scores and tests as in the other sections.
- TF link for A-dn and A-dnK27 (the share is the same for all TFs): share >= 0.02 and a q <= 0.05 peak summit of the TF in the element; also with >= 5 and >= 10 own reads in place of the peak. Gene score = summed share over elements with a peak of the TF. "Stage 1 rule" version: the peak rule plus peaks within 10 kb of the TSS, as in the current links. A-ownxdn: reads >= 2 / 5 / 10 as in the first comparison.
- Counts first: elements and summed activity inside and outside the ATAC peaks (union3), elements per gene, share of TF peak summits inside the elements, links per TF beside the current rule.
- Same reading as before: own above other TFs' after the swap, on development and held-out TFs.

## Amendment 5 (2026-12-14, before any of its numbers): links and the Figure 3 hubs
User, 20:42Z: "And how is the new one overlap with our hubs? give me some percentage please". Existing tables only: cobinding/results/ourrun_k50 cliques (FDR <= 0.05, at least 3 regions, max 1 Mb; RBBP4 from its sweep run), listed in ourrun_k50_clique_hubs_blacklist_removed/inputs.tsv. MCC region of a TF = a region in any of its cliques. Hub region of a TF = row of hub_regions.tsv (clique regions of all TFs merged) with that TF and at least one other TF (n_tfs >= 2); n_tfs >= 5 as a stricter count.
Link sets, one row per element-gene link: own reads + own peaks and own reads + ATAC elements (share >= 0.02, >= 5 own reads); current links (element with a q <= 0.05 peak summit, share >= 0.02; plus peak summit +/- 250 bp for the 10 kb rule). Overlap = at least 1 bp.
Per TF and pooled: % of links in hub / MCC regions, for promoter and other links; % of hub regions, MCC regions and cliques with a link; % of all q <= 0.05 peaks (summit +/- 250 bp) in hub / MCC regions as the comparison; % of the m73 hub TF-gene pairs that are linked, beside the % of all genes linked for the same TFs. Descriptive, no test.

## Amendment 6 (2026-12-14, before any of its numbers): inside ATAC vs low-accessibility, how it is done
Version: own reads + own peaks (picked by the rule; elements = the TF's q <= 0.05 peaks and all promoters). An element is inside ATAC if it overlaps a union3 ATAC peak by 1 bp, otherwise low-accessibility. Gene scores: inside only, low-accessibility only, both. Links (share >= 0.02, >= 5 reads): share of the whole sum, and share within the part.
Lists: each part's top N genes by score (N as before; only genes with a score above 0, so a list can be shorter; its size is given). Tests as before on all cells.
Random low-accessibility reference, 10 draws: every low-accessibility element that is not a promoter is moved to a random place that keeps its width, its reads and its signed distance to the nearest TSS (a random TSS on any chromosome), outside ATAC peaks and outside the TF's own peaks (up to 50 tries, then left out). Low-accessibility promoters stay. So depth and distance are matched and only the place is random.
Reading: low-accessibility binding adds something only if its own-minus-other-TFs value is above 0 and it is above the random reference, in development and held-out TFs. Groups: all 77, with links, broad, without links, development, held out.

## Amendment 7 (2026-12-14, before any of its numbers): the Figure 3 super-enhancer example hub
User: "No I mean the superenhancer example hub". Panel se_browser, chr19:430,001-1,950,000. Regions and edges: paper_figures/figure3/source_data/se_hub_edges.tsv (as drawn); super-enhancer SEdb SE_02_195100173, chr19:1,248,039-1,254,347. TFs shown: SOX4, NFYA, MBD3, E4F1, ZNF507, MLX, NME2, DR1, GLYR1, MTF2 (RBBP4 is not a track of this panel; its line is given apart).
Hub region = one node of the edge table; its intervals are all exact intervals of that node in the table (the super-enhancer node also has the whole super-enhancer). An element is on a hub region if it touches one of them.
Link sets as in amendment 5 (share >= 0.02 and >= 5 own reads; current Stage 1 links). Genes = the tested genes with the TSS in the window.
1 regions with a link (any panel TF; any TF that has an edge there), also without links to the region's own promoter; edges with a link at one end / both ends, by a TF of that edge, and both ends to the same gene by the same TF. 2 elements with a link inside the window (TF-element pairs, panel TFs) on a hub region, beside the same share for all q <= 0.05 peaks in the window. 3 genes linked. 4 per TF. 5 super-enhancer. 6 all-cell |z| >= 2 and 3 of hub-linked genes against the same TF's other linked genes (description only).
Output: sheets se_hub_chr19 and se_hub_chr19_lists in tf_abc_hub_overlap.xlsx; draft plots/se_hub_chr19_links.

## Amendment 8 (2026-12-14, before any of its numbers): do the ABC links support the hub edges?
User: "I want to know if our ABC modeling support our hub edges?"
Edge = two regions of the same TF in one Figure 3 cluster (cliques of amendment 5), more than 25 kb apart, counted once per TF. Classes: all; hub (at least one end in a hub region of that TF, amendment 5); hub, both ends; chr19 super-enhancer example hub (the 135 edges of se_hub_edges.tsv, any distance, through the TFs named for each edge). Region type: promoter (touches TSS +/- 250 of a tested gene), other promoter (TSS of another gene), distal.
Support by the same TF's own ABC links (sets as in amendment 5; denoised ATAC later): S1, promoter-distal edges only: the distal end is linked to the gene whose promoter is the other end (main). S2: both ends are linked to a common gene. S3: both ends carry a link.
Reference 1: 10 pairs per edge of the same TF's regions (the region set the clusters were called from), distance within 10 %, same two region types, not in one cluster together. Reference 2, stricter: also the same chromosome and the same read tertile of each end. Edges without any matched pair are left out of both sides of the ratio.
Added after the first numbers: the read tertiles left hub edges with more reads than their matched pairs (18 vs 11 per region), and the own-binding score is made of reads. So a reference 3: as reference 1, with each end also in the same narrow read bin (12 bins: deciles, the top one split at 95 and 98 %). Sheets with the ending _reads.
Hi-C: mean balanced 5 kb contact between the ends, edges against the matched pairs.
Given: pooled %, matched %, ratio with a 95 % interval from resampling TFs (2,000), pooled without ETS2 and RBBP4, and per TF (at least 20 edges of that kind) min, median, max and the number of TFs above their matched pairs. Reading: ABC supports the edges if the ratio is above 1 against reference 2, with its interval above 1.
Output: sheets hub_edge_support, hub_edge_support_per_TF, hub_edge_chr19 in tf_abc_hub_overlap.xlsx.

## Amendment 9 (2026-12-14, before any test number of the denoised links): hub edges and CV on the denoised links
Link sets, fixed before the precision tests are read: (a) E-dn, DN-sub, A-dn with the Stage 1 rule (share >= 0.02 and a q <= 0.05 peak in the element, plus peaks within 10 kb of the TSS), like for like with the current links; (b) E-dn, DN-sub, A-ownxdn (share >= 0.02 and >= 5 own reads), like for like with own binding. Current links beside them.
Hub edges: amendment 8 unchanged, references 2 and 3 (read bins). Sheets with the ending _dn. CV: m83 unchanged, sets (a), (b) and A-dnK27 with the Stage 1 rule.
The table with the three settings (current ABC, own binding, denoised ATAC) uses (a) for denoised ATAC and own reads on own peaks for own binding; the best of the 12 denoised versions is named beside it, with the number of versions tried.
Added before the precision tests were read: the same two analyses on the denoised version picked by the rule of the first comparison (largest own minus other TFs' rho with |z| on all 77 TFs; within 0.001 the larger swap ratio). CV at the same list size as the current links; hub edges with its own cutoff (Stage 1 rule for A-dn and A-dnK27, >= 5 own reads for A-ownxdn). Sheets with the ending _dnbest.

Outputs: out/tf_abc_comparison.xlsx, link tables per TF (not in git); Mac perturbseq_matrix/binary_overlap/stage1_tf_abc/ and Figure5/stage1_tf_abc/.
