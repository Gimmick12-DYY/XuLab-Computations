# Research Journal — XuLab-Computations

A durable, chronological record of **major** updates: what changed, why, and the
outcome/decision. This is the place to review the arc of the project later.

**Scope.** Single-cell TF binding for the ~78-TF HEK293T scCUT&Tag "TF1000cells"
panel: imputation of sparse per-TF binding, benchmarking against bulk, and
downstream biology (peak calling, motif enrichment, TF co-occupancy / complexes,
A/B compartments, ChromHMM state analysis).

**How to use this file.**
- Newest entries at the top of the log (reverse-chronological).
- One entry per *major* update (a new pipeline, a resolved confound, a corrected
  method, a key biological finding). Routine commits stay in git.
- Each entry: date, one-line title, **Context / Change / Outcome** (+ **Files** or
  **Commit** when useful). Convert relative dates to absolute.
- Seeded 2026-09-13 from git history, the memory notes, and
  `CHANGES_July_to_August_2026.md` (which remains the detailed July→mid-Aug record).

**Environment note.** Code runs on the Longleaf cluster
(`/work/users/d/y/dyy12/XuLab`) via commit → push → pull; a stale checkout on the
cluster is the usual cause of "unchanged output."

---

## Log (newest first)

### 2026-12-18 to 12-20: m84 link rule settled (binding x histone mark, Hi-C contact); no setting lifts our or imputed links above random; why imputed links so many genes
- **Link rule history.** 12-18 19:13Z: Yuyang picked the published ABC score >= 0.02, with the TF's own peaks added as sites (P2). The same evening (20:09Z) this was replaced by binding x histone mark: own peaks as the only sites, activity sqrt(peak strength x H3K27ac), x H3K27me3 for the 7 repressors (EZH2, MTF2, PCGF6, RBBP4, RBBP7, SETDB1, HP1), x Hi-C contact, share >= 0.02 among the TF's peaks, 100 kb, every passing gene per peak. No peaks dropped, no 20 kb limit (Yuyang: 20 kb loses distal enhancers). The 7 ENCODE ChIP-seq sets without p values were called again (MACS2, p < 1e-5 and q < 1e-2). 12-20 01:49Z (card): links beyond the neighbouring 5 kb bin also need a Hi-C value of at least 1.5 times the typical value at that distance. This is the main rule now. Tests of one gene per peak, strongest gene plus half as strong, and super-enhancer-only multi-gene links stay as side files.
- **Hi-C.** Under 10 % of the long (> 20 kb) links sit on a called loop (Peakachu 0.7, anchors + 5 kb): ChIP-seq 8.7 %, ours 7.0 %, random positions 6.2 and 5.9 %. Neither the 2019 paper nor the ABC code (v1.1.2) has a contact cutoff. The code adds a much larger distance term than the paper does; using the paper's term changes almost nothing. Asking for more contact puts more long links on loops (1.5 times typical: 17.3 % and 15.2 %; loops come from the same map, so part of this is built in), but it buys nothing against the knockdowns for our data. ChIP-seq 1.06 to 1.11 times matched random, recall 50 to 41 %. Ours 1.00 at every level. With loops as the only contact, recall falls to 5 to 7 % and neither source is clearly above random.
- **Same-gene control boxes (PI's suggestion).** Each list is shown beside the same genes in non-targeting control cells, plus all tested genes. Knockdown boxes are wider than their controls in about half of the TFs. For our data the unlinked genes widen just as much (knockdown CV over control CV 1.09 linked, 1.09 unlinked), so this reflects the knockdown, not the links. ChIP-seq shows a small difference (1.12 against 1.08).
- **One setting at a time from the main rule (|z| >= 2.5, matched random, about 55 rows on the same knockdowns).** Settings: share 0.05 to 0.20, window 50 kb to 1 Mb, contact 1 to 3 times typical, stricter peak cutoffs, mark peak required, binding only, no own-promoter links. No setting moves our data (0.97 to 1.02) or the imputed data (0.99 to 1.03) off matched random. The imputed 1.03 scores the same against other TFs' knockdowns (own over swapped 1.00 to 1.01). ChIP-seq goes from 1.11 to at most 1.15, with shorter lists and lower recall, and the ranges overlap (1.08 to 1.14 against 1.11 to 1.19). The 1.15 row (a mark peak required) is distorted by a small H3K27me3 peak file (6,003 peaks); for the 15 H3K27ac TFs the list only goes from 3,482 to 3,317 genes. Main rule kept.
- **Why imputed links so many genes (18 ChIP TFs).** Median 9,649 genes per TF. 78 % are linked by a peak on the gene's own promoter, and 70 % of the 11,227 tested gene starts carry an imputed peak for the typical TF (ours 6 %, ChIP-seq 16 %). Imputed holds 7.6 times the raw calls. The added calls are nearly the same for all TFs (correlation between TFs 0.85, raw 0.17) and follow ATAC (0.54) more than the TF's own raw calls (0.25). Calling the imputed peaks with ATAC as background roughly halves the lists but does not show up in the knockdowns.
- **Own-ChIP signal.** Imputation lowers own-ChIP-seq signal for CTCF (2.64 to 1.09), HP1 (2.04 to 0.79), MBD3 (1.74 to 1.07) and RBPJ. But the typical TF has no such signal in the raw data either (median 0.89 raw, 0.98 imputed). So this is not a general loss of TF-specific signal.
- **Imputation read-through (12-20, code only).** Each TF has its own model, trained from scratch in the style of scBasset (not a pretrained scBasset). The model sees DNA sequence only. Raw calls are positives, random bins are negatives, and a ranking term upweights bins with calls in many cells. One cutoff per TF is meant to add 3 times the raw calls. Suspected bug: the cutoff is estimated from one stretch of about 4 Mb of neighbouring bins with the same seed for every TF, not genome-wide. The size assumes about 1,000 cells per TF. This is NOT yet confirmed from the Longleaf logs. Yuyang chose to fix the cutoff and re-score without retraining (separate thread). No result yet.
- **Benchmark unchanged:** Perturb-seq targets |z| >= 2.5, all cells (12-15 card).
- **Files:** regulatome/m84_redo/SPEC.md (sections from 12-18 on), out/binding_histone, out/chip_recall, out/super_enhancers, out/imputed_why, out/regulome_stage1/parameter_sweep_one_change_at_a_time_dec20.xlsx.

### 2026-12-19: genome-wide search for enhancer to gene examples (m88)
- All 77 TFs, current 100 kb links of our q 0.05 peaks, loop-joined links up to 1 Mb, and ChIP-seq peaks with 5 own reads. Needed: enhancer state, ATAC peak, under half exonic, |z| >= 2.5 with FDR < 10 %. 181 TF-gene pairs, 15 TFs (E4F1 117, NME2 37).
- Chance (knockdowns exchanged between TFs): 181 against 137, p 0.22; without E4F1 64 against 123. So picked examples, not evidence for the links as a whole.
- Picked after a look at motif, reads, cells and neighbouring genes: ZBTB7A-PLPPR3, CTCF-UBL3, E4F1-MYDGF, ZNF507-GNPTG, E4F1-GTPBP3, NME2-ZNF608, MAZ and E4F1-TMEM14A, CTCF-UBQLN4; 8 backups. Own reads are few (3 to 16).
- Files: regulatome/m88_example_search; Mac Figure5/genome_wide_examples (workbook, one sketch).

### 2026-12-17 — m87 Picked examples: one TF at an enhancer, linked to a gene that responds to its knockdown
- **Question:** Yuyang: more examples like the chr19 super-enhancer plot, with one TF at an enhancer and the gene promoter it regulates.
- **Screen:** all own-binding links, site over 5 kb from gene starts in a ChromHMM enhancer state, 10+ own reads and 2x the other TFs, |z| >= 2.5. 10,713 TF-gene pairs, 384 respond, 269 expected after exchanging knockdowns between TFs (p 0.08). Pairs with a module edge of the same TF: 7 of 66, 1.6 expected (p 0.004), but 3 of the 5 on a loop are exonic sites.
- **Exonic sites (changed the filters after the first table):** 78 % of the candidates outside ATAC peaks have over half of their reads in exons (24 % inside), so they are probably RNA-derived; E4F1 at chr11:62,888,623 (EEF1G, z -17.5) is one. Added: ATAC peak, under half of the reads exonic, response FDR < 10 %, within 1 Mb.
- **Outcome:** 23 examples (E4F1 14, NME2 8, ZNF507 1), 6 drawn: ELOB, UPF1, GTF2H5, UBL7, MYDGF, ATP6V0C. MYDGF is the cleanest (no E4F1 peak at its promoter). Examples only, not validation; most rest on 10-15 reads.
- **Files:** regulatome/m87_locus_examples (SPEC.md, m87_screen.py, m87_select.py, m87_plot.py).

### 2026-12-16 — m84 Our promoter signal, cell choice, and boxes of ChIP-seq, ours and random
- **Promoter signal (19 TFs with ChIP-seq):** 13.0 % of the ChIP-seq top 200 promoter genes have one of our peaks (matched random 10.4 %). Spearman of our reads with ChIP-seq -0.03 to 0.28, about 0 once the reads of the other 78 TFs are accounted for. Median TF 656,351 reads, 2 own reads at the typical promoter, so low depth may hide agreement.
- **Ranking by own reads over the other TFs or ATAC:** 19 ChIP TFs 0.90x and 1.02x; 10 TFs with FDR targets 1.28x and 1.29x, carried by NRF1 (without it 1.14x, 0.96-1.36). NRF1 alone: 24-29 % respond against 13-15 %. Main transcript (MANE) starts do not change the promoter test.
- **Cell choice (side test, benchmark unchanged):** controls matched on sgRNA 2.8x targets over control, escapers removed 2.4x, all cells 2.1x (77 TFs). Escaper removal repeats best (26 strong TFs: 28 % of targets in the other half of the cells, 15 % for as many random cells). Mixscape-style call not usable: 5-25 % responders among control cells. Binding-BC top 1,000 stays 0.97-1.05x matched random in every version.
- **Boxes (asked by Yuyang):** fold change boxes of ChIP-seq, our and random genes look alike; the share of responding genes separates them (promoter peaks 5.1 %, 2.4 %, 2.6 %).
- **Open:** whether the 10 TFs with FDR targets become the main benchmark.
- **Files:** regulatome/m84_redo: m84_promoter_signal.py, m84_promoter_signal_loo.py, m84_own_promoter_mane.py, m84_cell_choice.py, m84_cell_choice_lists.py, m84_boxes_chip_ours_random.py.

### 2026-12-15 — m84 Binding-BC links do no better than random genes of the same expression; ChIP-seq promoter peaks do
- **Correction:** the 1.09x gain of own binding over random at |z| >= 2.5 (entry below) was expression. Linked genes are more highly expressed, and such genes pass the z cutoff more often. Against random genes with the same control expression (20 bins, 1,000 draws): own binding 0.98x (0.95-1.03), old ABC 0.96x, denoised 0.96x (69 TFs, top 1,000). Best case, 26 TFs and top 10 %: 1.05x (0.99-1.11). Matched random is the default comparison from now on.
- **Corrected matrix:** the 9 TFs with several guide pairs had their z averaged over pairs, which shrinks the z to 0.7 of its spread and left them 5-16 targets. With cells pooled: 22,304 targets (was 20,776), all 77 TFs with 50 or more. Comparison of the models unchanged. New file out/guide_pooling/benchmark_all_cells_guides_pooled.npz, old one kept. Two pairs of one TF hardly agree (r -0.02 to 0.08).
- **Positive control (19 TFs with ChIP-seq):** genes with a ChIP-seq peak at the promoter (top 200 per TF) respond at 5.0 % against 2.5 % for matched random, 2.04x (1.64-2.63); mostly CTCF, ZNF143, FOXK1, SETDB1. ChIP-seq ABC 1.13x (1.04-1.24). Genes with one of our own peaks at the promoter: 0.95x (0.79-1.17); 69 TFs 0.96x (0.88-1.06). Same at top 100 and 500. The Perturb-seq can show real targets; our peaks mark other promoters than ChIP-seq (CTCF: 6 shared genes in the two top 200).
- **Spread:** 90 % of genes stay within about 14 % of control, so CV of fold change hardly separates any gene set; mean |z| and the share of responding genes do.
- **P values:** 1,000 control draws with matched cell number and lanes. Control cells alone would give 48 % of the targets at |z| >= 2.5 (65 % at 2, 28 % at 3). FDR 10 %: 6,815 targets, 10 TFs with 50 or more. No labelled repeats in the screen.
- **Gene start:** the ABC gene list uses the most upstream start of any transcript (GENCODE 46); 17.9 % of tested genes are more than 1 kb off the MANE Select start. Precision is the same for these genes. Not changed.
- **Files:** regulatome/m84_redo: m84_expression_matched.py, m84_guide_pooling.py, m84_chip_boxes.py, m84_own_promoter.py, m84_spread.py, m84_p_draws.py, m84_p_values.py, m84_single_kd.py, m84_hub_per_tf.py, m84_gene_start.py.

### 2026-12-15 — m84 Stage 1 benchmark moved to |z| >= 2.5
- **Decision (Yuyang):** Stage 1 targets are now |z| >= 2.5 on the all-cell knockdowns. Links unchanged (top 1,000 genes per TF); the list cut is still open; Stage 2 on hold. The |z| >= 2 files stay.
- **Benchmark:** 20,776 targets over 77 TFs (was 55,169), median 194 per TF, 68 TFs with 50 or more, 2.2x the control-cell count (was 1.6x), 7.9 % repeat in half splits. E4F1, NRF1, NME2, DNMT1 and ZNF746 hold 31 % of the targets.
- **Three models, 69 TFs, top 1,000, precision / recall %, hits over random, own over swapped TF (p):** old ABC 2.7 / 7.9, 1.02, 1.05 (.19); own binding 2.8 / 9.3, 1.09, 1.04 (.12); denoised ATAC 2.7 / 7.6, 1.01, 1.06 (.17). Top 10 % per TF: 1.02, 1.15, 0.92 over random; own binding then misses all targets for 14 TFs. For own binding about half of the TFs are no better than random at either cut.
- **ChIP-seq ABC, 19 TFs:** ChIP 2.4 / 9.9, 1.12, 1.12 (.007); own binding 1.03, 0.94 (.84); old ABC 1.03, 1.07 (.19).
- **Caveat:** 14 target rules were compared before this one was chosen; p values are uncorrected and descriptive.
- **Files:** regulatome/m84_redo/m84_stage1_z2p5.py; out and plots in stage1_z2p5/. Commit 121a8a3.

### 2026-12-15 — m84 Stage 1 checks: list length, stricter targets, ChIP-seq inputs in hg38, edges shared by several TFs
- **Question:** Yuyang: are the lists too long, should the Perturb-seq targets be stricter, are all ChIP-seq inputs hg38, and how much of the coordinated binding does ABC support? Every plan committed before its numbers. All on |z| >= 2 all-cell knockdowns, 69 TFs, unless stated.
- **Three models, top 1,000 genes, precision / recall %, hits over random:** old ABC 6.9 / 7.8, 1.02; own binding 7.0 / 9.0, 1.06; denoised ATAC 6.9 / 7.6, 1.02. A perfect 1,000-gene list would reach 87 % recall.
- **List length:** uncapped lists are no better than random (1.00, median 5,524 genes). Stricter peak, read or share cutoffs do not lift uncapped lists above 1.02. Cutting each own-binding list to its top 10 % gives 1.10 (median 553 genes; swap p 0.034, not corrected). No change of rule yet.
- **Stricter targets (14 rules):** |log2FC| >= 1.5 leaves 2 targets, 1.5x leaves 799 (median 2 per TF, 1.8 times chance, weakly expressed genes). |z| >= 3 leaves 7,975 (median 49, 38 TFs with 50 or more, 3.8 times chance against 1.6 now). The models do not separate at |z| >= 3 (1.10, 1.09, 1.06). Suggested |z| >= 3; waiting for a decision.
- **Genome versions:** two ChIP peak files were hg19 (GEO: GRCh37): ZNF282 GSM2466516, peaks called again from the hg38 reads, and ZNF79 GSM2466669, left out. The other 23 peak files and 7 read files are hg38 by repository record, header and peaks past the hg19 chromosome ends. MLX, RELA, PCGF6, HP1, WIZ and ZNF644 ChIP peaks are almost never in HEK293T open chromatin, so those inputs are weak or not comparable.
- **ChIP-seq as ABC input, 19 TFs, peak signal:** 6.6 / 9.4 %, 1.06 over random, own against swapped TFs 1.06 (p 0.016); own binding 6.4 / 8.1 %, 1.06, swap 0.97 (p 0.79); old ABC 1.01. On the 11 TFs with 25 % or more of their ChIP peaks in ATAC (chosen afterwards): ChIP 1.09, swap 1.08 (p 0.007); own 1.03, 0.98.
- **chr19 hub, each edge counted once:** 18 of 50 edges (36 %) have an own-binding link of the same TF, 7 with the top 1,000, 0 with old ABC. 41 edges have one TF, 9 have two or more; of those 5 are supported by at least one of their TFs, 2 by all. All hub edges: 801 of 8,017 (10 %). The matched comparison of m81 shows no enrichment. Units: 66 and 9,227 are region pairs, 63 and 8,638 edge-TF pairs.
- **Decision:** Stage 2 is on hold until Stage 1 is finished; CV of fold change is not a Stage 1 result (Yuyang).
- **Files:** regulatome/m84_redo/out/three_models, out/target_rules, out/edge_multiplicity; m85_weak_signal/out/hg38_fix, out/build_check. Jobs 13340365, 13341503, 13341769, 13342096, 13342277, 13342278, 13343468, 13343743.

### 2026-12-15 — m85 Why the Figure 5 signal is weak: ChIP-seq as ABC activity, bulk knockdowns, reproducible targets, read depth
- **Question:** Yuyang: is the weak overlap due to Perturb-seq, to our shallow binding data, or both? Plan committed before numbers (816d99c); the peak agreement check was added after the ChIP numbers (4feb732).
- **Perturb-seq:** random control cells of the same number give about 35,000 TF-gene pairs at |z| >= 2, the knockdowns 55,169. 9 of 77 TFs have more than twice chance. 3,850 pairs reproduce in at least 10 of 20 half splits (median 12 genes per TF, 64 % in five TFs).
- **Own links by knockdown strength (genes at |z| >= 2):** strongest third 11.6 % vs base 10.2 (real / swapped 1.06, p 0.02), middle 5.8 vs 5.7, weakest 2.6 vs 3.1. Gap vs number of changed genes rho 0.48, vs reads 0.18 (p 0.12). On reproducible targets 0.59 vs 0.45 % (swap 1.12, p 0.18).
- **Correction (same day):** the ZNF282 and ZNF79 ChIP peak files were hg19. The peak-based ChIP numbers below are replaced by the 19-TF numbers in the entry above; read-based numbers on our elements stand.
- **ChIP-seq as activity:** 6 TFs with reads 7.2 % on ChIP peaks, 7.8 % on our elements, own 6.8, current 6.5; the gain is CTCF (19.6 vs random 12.3; own 11.7). Without CTCF 5.5 and 5.5 vs own 5.8. 14 TFs with peak files only 6.3, own 6.2.
- **Bulk knockdowns:** RELA siRNA (GSE1676) shares 21 targets with our RELA knockdown, 28.5 expected; ZNF507 knockout (GSE172285) leaves 2 usable targets. Neither can decide.
- **Read depth:** half the reads keep 60 % of the top 1,000 genes, a quarter 40 % (10 deepest TFs); mean gap 1.43, 1.26, 0.77 points.
- **Our peaks vs ChIP-seq of the same TF:** 10.1 % of CTCF peaks are in a CTCF ChIP peak (other five TFs 1.4 to 3.6 %). For MAZ, ZBTB7A, ZIC2, ZNF282 and ZNF777 the own peaks are no closer to their own ChIP than the peaks of the other TFs are. Peak calls are weak: CTCF 3,640 peaks at q < 0.05, 417 at q < 0.01.
- **Ranking:** ranking genes by the plain sum of activity x contact raises the overlap with ChIP (134 to 331 of 1,000, chance 89), but as much for other TFs; precision does not change.
- **Outcome:** both sides limit the result. No link rule changed.
- **Files:** regulatome/m85_weak_signal/out/{chip_abc,bulk_knockdowns,gold_standard_checks,thinning,chip_agreement}.xlsx. Jobs 13337717, 13337719, 13337389, 13337390, 13337391, 13338198.

### 2026-12-14 — m84 Figure 5 redone on own-binding links, top 1,000 genes per TF, all-cell knockdowns
- **Question:** Yuyang: cap each TF at 1,000 genes (RBBP4 reached 100 % recall by linking most genes) and redo Figure 5 on the own-binding ABC links and the all-cell knockdowns (|z| >= 2, 77 TFs, 53 development, 24 test).
- **Stage 1:** precision 7.0 % vs base 6.4. Changed after knockdown, median TF 5.85 % linked vs 5.70 % random. CV of fold change 0.078 vs 0.077.
- **Panel gain, mean average precision per TF, test TFs:** all 79 TFs minus one TF -0.050 (-0.113 to 0.008); with partner TFs and coordinated binding +0.126 (0.025 to 0.224), 18 of 24 TFs. No model beats the plain Stage 1 list at its own size.
- **Direction and matrix:** up or down called right 47 to 52 %; a TF's own knockdown does not stand out (p 0.25).
- **Files:** regulatome/m84_redo/out/own_top1000, plots/own_top1000; Mac Figure5/redo_own_binding_top1000. Nothing old deleted.

### 2026-12-14 — m81 Denoised ATAC as ABC activity, per-TF table, and the Hi-C filtered super-enhancer hub
- **Question:** Yuyang: use denoised ATAC signal instead of ATAC peaks as ABC activity; precision and recall per TF for the new and old links; hub edges without Hi-C support removed, and the ABC overlap checked again.
- **Denoised ATAC:** pooled cut sites of three HEK293T datasets, MACS2 pileup against local background, 12 versions. 1,012,998 elements, 94 % outside called peaks, but only 2 to 8 % of the links with share >= 0.02 start there.
- **Precision, all cells, |z| >= 2, 69 TFs, same list size (base 6.49 %):** current 7.17 %, own binding 7.22 %, denoised 7.07 % (version picked by the rule 7.14 %). Observed / TF-swapped 1.003, 1.005 (p 0.10), 0.999 (picked version 1.005, p 0.12). No setting finds TF-specific targets. Per TF, own binding beside current: 31 up, 29 down, 9 equal; denoised: 30 up, 31 down, 8 equal.
- **Super-enhancer hub:** 50 of 135 edges are on a Hi-C loop. A same-TF link lands within 5 kb of the other end for 18 of 50 (7 under the old 250 bp rule). The 5 kb rule was chosen after looking.
- **Reference with the same rule (TF-edge pairs):** 34.8 %; read-matched pairs ratio 1.57 (1.05 to 2.44); read-matched pairs that are also on a loop, the deciding one, 31.4 vs 24.6 %, ratio 1.27 (0.68 to 2.49). All hub edges on loops 1.04 (0.92 to 1.21). So the example fits the data but is no evidence of enrichment.
- **Redo:** link tables frozen in regulatome/m84_redo/out/{own,current}/links.tsv.gz; nothing else run. Own binding at its cutoff links 34 of 77 TFs to more than half of the genes (current 16).
- **Files:** regulatome/m81_tf_abc/out/tf_abc_comparison_dn.xlsx, tf_abc_per_tf_precision_recall*.xlsx, tf_abc_hub_overlap.xlsx (se_hub_chr19_audit, hub_edge_support_hic). Jobs 13219970, 13226917, 13227629, 13232559, 13233058, 13233060, 13233751.

### 2026-12-14 — m81 ATAC split: own binding inside ATAC peaks vs low-accessibility regions
- **Question:** does our binding in low-accessibility regions add to the TF-specific ABC links? Own reads on own peaks; low-accessibility = no overlap with a union ATAC peak. Reference: the same elements moved to random low-accessibility places at the same TSS distance (10 draws; 8.6 % could not be placed).
- **Counts (79 TFs):** 92.9 % of reads lie outside ATAC peaks; 590,097 links start in low-accessibility elements, 440,123 inside ATAC; 148,721 of 386,144 linked TF-gene pairs (38.5 %) are found only through low-accessibility elements.
- **Result, all cells, 77 TFs, |z| >= 2, same list size:** precision 7.03 % inside, 7.09 % low-accessibility, 7.09 % both, base 6.38; moved elements 6.95 % (6.92 to 6.99). Observed / TF-swapped 0.999, 1.005 (p 0.12), 1.003. Own minus other TFs, rho with |z|: 0.0006 (p 0.75), inside the range of the moved elements. By the rule set before the numbers low-accessibility binding adds no TF-specific signal.
- **Files:** regulatome/m81_tf_abc/out/tf_abc_comparison.xlsx (atac_split_counts, atac_split_tests, atac_split_per_tf), plots/tf_abc_atac_split_*. Jobs 13223167, 13223168.

### 2026-12-14 — m77 Gain from profiling many TFs together
- **Question:** Yuyang: the big picture is the gain from profiling multiple TFs at the same time. Is a knockdown response ranked better from the binding of all 79 TFs than from the TF's own binding? 63 TFs, held-out TFs and genes, no RNA-seq, current ABC links.
- **Result, all cells (main; average precision per TF, 20 test TFs):** own TF 6.41 %, all 79 TFs 6.55 %, gain 0.14 (0.02 to 0.25), development 0.20 (0.08 to 0.32). Over own TF + ATAC: test 0.19 (0.10 to 0.28), development 0.05 (-0.03 to 0.14). Over panel totals without TF names: -0.03 (-0.12 to 0.07). Own knockdown vs others: p 0.44 on test. So the panel helps a little, and which TFs are in it does not matter.
- **Top 25 % cells (side):** gain 0.72 (0.49 to 0.96) on test, but the prediction fits other knockdowns as well as the own one (rho 0.102 vs 0.101); these cells carry the shared signal found in m78.
- **Files:** regulatome/m77_tf_specific_model/out/all_cells/panel_gain.xlsx, out/panel_gain.xlsx, plots_all_cells/. Jobs 13218792, 13218794, 13215035, 13215065, 13223474.

### 2026-12-14 — m81 ABC support for the Figure 3 hub edges
- **Question:** Yuyang: does our ABC modeling support our hub edges? Support = the distal end is linked to the gene at the promoter end, or both ends are linked to a common gene, by the same TF's links.
- **Result, own reads on own peaks:** hub edges 10.3 % (promoter-distal) and 11.2 % (common gene); pairs of the same TF at the same distance and type 7.7 % and 4.3 %; with reads matched as well 11.0 % and 10.5 %, ratio 0.85 (0.77 to 0.98) and 1.05 (0.98 to 1.13). So no support beyond read depth. Super-enhancer example hub: common gene 45.1 % vs 34.1 % read-matched, ratio 1.32 (1.13 to 1.53); current links 1.5 %. The read matching was added after the first numbers.
- **Files:** regulatome/m81_tf_abc/out/tf_abc_hub_overlap.xlsx (hub_edge_support, hub_edge_support_reads, hub_edge_chr19). Jobs 13222814, 13222994.

### 2026-12-14 — m81 TF-specific ABC: own binding as activity
- **Question:** Yuyang and the PI: replace ATAC in the ABC model with each TF's own binding. Six versions (elements: ATAC elements, own peaks + promoters, 5 kb bins; activity: own reads, or own reads x H3K27ac), same Hi-C contact. The code gives back all 54,390 current ABC links and every Stage 1 link. Jobs 13218574, 13218576 (all cells), 13218577 (top 25 %).
- **Result, all cells, same list size as the current links (69 TFs):** precision 7.17 to 7.28 % (current 7.17, base 6.49), observed / TF-swapped 0.997 to 1.005 (current 1.003), no p below 0.05; score vs |z| own TF no better than other TFs. No version is ahead. By the rule set before the numbers: own reads on own peaks (a tie). NRF1 is better with own binding (29.2 vs 23.8 %, base 20.8), but reads within 10 kb do as well (30.9).
- **Hubs (Figure 3 tables, 58 TFs):** 7.2 % of own-binding links start in a hub region, current links 6.5 %, all peaks of these TFs 2.0 %. Job 13220598.
- **Next:** denoised ATAC as activity (asked the same day), then the choice of links, then the redo of Figure 5.
- **Files:** regulatome/m81_tf_abc/out/tf_abc_comparison.xlsx, tf_abc_hub_overlap.xlsx, plots/tf_abc_summary_*.

### 2026-12-14 — m83 CV before / after knockdown, linked vs random genes (draft, all cells)
- **Question:** Yuyang: CV of the predicted genes beside an equal number of random non-predicted genes; plain random, no matching. The CV is taken across all genes of the set (SD / mean of the fold change), because genes go up and down; the first draft (per gene, two means) was wrong and is replaced.
- **Result (69 TFs):** current links 0.0749 vs 0.0766 random, ratio of the typical TF 0.980, linked above random in 19 TFs; own binding at the same list size 0.0728 vs 0.0765, ratio 0.964, 16 TFs. SD of log2 fold change gives the same. NRF1 is the exception: 0.114 vs 0.091 with own binding (p 0.001), 0.101 vs 0.092 with the current links. Own binding by its own rule, 40 TFs not linked to over half of the genes: ratio 1.008, p 0.008.
- **Next:** the same on the denoised ATAC links. Job 13221868.
- **Files:** regulatome/m83_cv_before_after/out/cv_before_after_draft.xlsx, plots/.

### 2026-12-14 — m78 amendment: why the top 25 % z had a shared signal
- **Result:** the controls were not selected by sgRNA level. With the same cut on control cells the correlation between different knockdowns falls from 0.189 to 0.001; matching on total UMI changes nothing. Targets at |z| >= 2 fall from 63,903 to 36,818. All cells stay the benchmark; all cells with sgRNA-matched controls has the widest own / other gap (0.129 vs 0.090), kept as a side check only. Jobs 13218782, 13218783.
- **Files:** regulatome/m78_cell_selection_check/out/cell_selection_controls.xlsx.

### 2026-12-14 — m82 Benchmark decision: all knockdown cells replace the top 25 %
- **Decision:** Yuyang chose all cells for the Perturb-seq benchmark ("Switch to all cells"). Reason: m78, the top 25 % z carries a signal shared by all knockdowns. 77 TFs usable (not GLYR1, SREBF2); the top 25 % (63 TFs) stays as a side table and z_top25 is kept.
- **Split:** split_v2 = sealed split_v1 plus ZNF367 (development). Spec `3172fea` before numbers; job 13218438.
- **Result, current Stage 1 links at |z| >= 2, 77 TFs:** 220,633 links, 55,169 targets, precision 7.17 % at base rate 6.38 %, recall 28.7 %, observed / TF-swapped 1.003 (p 0.28); held out 1.000. The links are still not TF-specific.
- **Also asked the same day:** redo all Figure 5 outputs on the new ABC links and this benchmark; old ones may be deleted after that. Nothing deleted yet.
- **Files:** regulatome/m82_all_cell_benchmark/out (benchmark_all_cells_z.tsv.gz, benchmark_all_cells_targets_z2.tsv.gz, stage1_all_cells.xlsx).

### 2026-12-14 — m79 TF to gene network
- **Question:** Yuyang, on the TF network draft: "where are the genes?". Each TF's 10 (25) strongest linked genes, current links.
- **Result:** 71 TFs, 340 genes, 710 links (top 10). 11.0 % of tested links change on all cells vs 6.5 % of the same TFs' other genes; with knockdowns swapped between TFs the same genes change 9.6 % (p 0.10; top 25: 10.2 vs 8.9 %, p 0.03; swap added after seeing the rate). So most of the gain comes from genes that respond to many knockdowns. UBB is in the top 10 of 33 TFs.
- **Files:** regulatome/m79_tf_network_overview/out/tf_gene_network.xlsx, plots/tf_gene_network_K10_*. Draft; redraw on the new links.

### 2026-12-14 — m78 Is the gold standard weak because only the top 25 % of cells are used?
- **Question:** Yuyang: "I think one reason of having a lame gold standard here may be the fact that we only use that top 25% cells maybe? Should we just use everything instead". Same z code for top 25 %, top 50 %, all cells, random 25 % (10 draws). Spec `23899aa` before numbers; jobs 13216560, 13216562. Top 25 % reproduces z_top25 (largest difference 0.004).
- **Result:** split halves, same TF vs other TFs (63 TFs): top 25 % 0.218 vs 0.189; top 50 % 0.227 vs 0.180; all cells 0.091 vs 0.000; random 25 % 0.032 vs 0.000. Own TF first 6 / 9 / 13 / 10 of 63. The signal shared by different knockdowns comes from choosing cells by sgRNA level. All cells have the largest own - others gap (0.090 vs 0.029; difference 0.062, 95 % interval 0.042-0.082); at equal cell number no selection is clearly better. Binding still shows no TF-specific match with any selection (Stage 1 swap ratio with all cells 1.004, p 0.21; matrix diagonal below off-diagonal). Median rho of reads within 10 kb vs signed z falls from 0.087 to 0.007 with all cells, so the m75 value mostly matched the shared signal.
- **Open:** the benchmark is unchanged until Yuyang decides. Likely cause, not tested: high-sgRNA cells are compared with all control cells; next check = controls with matched sgRNA level. Earlier results on the top-25 % z (Stage 2 models, m77) carry the shared signal.
- **Files:** regulatome/m78_cell_selection_check/; Mac perturbseq_matrix/stage2_ml/cell_selection_check.xlsx; Figure5/cell_selection/.

### 2026-12-14 — m79 Network of the 79 panel TFs from Stage 1 links (draft)
- **Question:** Yuyang, with a published network figure: "This shows the big picture of our regulome". Edge A -> B = Stage 1 link of TF A to the gene of TF B; Perturb-seq only as a mark. Spec `a6f6e01`; jobs 13216629, 13217233.
- **Result:** 1,795 edges from 67 TFs (773 promoter, 614 ABC distal, 408 within 10 kb). 8.6 % of the measured edges change after knockdown (top 25 % z), 9.1 % of all measured TF pairs, so the mark does not support the edges. Draft figure: promoter links of non-broad TFs, 377 edges, 75 TFs.
- **Files:** regulatome/m79_tf_network_overview/; Mac Figure5/tf_network_overview/.

### 2026-12-14 — m76 Stage 2 predicted vs actual knockdown response, TF by TF matrix
- **Question:** Yuyang: "what I meant is the stage 2 result: targeted gene with its direction right? (or projected knockdown responses basically) and the actual (perturb-seq responses)". 56 predicted TFs (rows) x 63 actual knockdowns (columns), held-out models (m72 rung ABC + ATAC + ChromHMM, no RNA-seq). P1 = P(responder) x (2 P(up) - 1); P2 = called direction of the top links; P3 = regression of signed z. Spec `5a3de39` before numbers; jobs 13214120, 13214122, figures 13214627.
- **Result:** linked genes, own vs other knockdowns: P1 rho 0.100 vs 0.095 (one-sided permutation p 0.14), P3 0.109 vs 0.101 (p 0.057; 0.10 without RELA, which has 19 links), P2 top 10 % 0.051 vs 0.054. Own knockdown first in its row: 1 (P1) and 3 (P3) of 56 TFs, about 1 expected. The predictions mostly describe genes that move the same way after many knockdowns. The raw-read matrix (m75 amendment `f98fb60`, job 13213887) gives the same picture: +-10 kb, signed z, 0.084 vs 0.085, p 0.26.
- **Files:** regulatome/m76_stage2_prediction_matrix/out/stage2_prediction_matrix.xlsx; Mac perturbseq_matrix/stage2_ml/stage2_prediction_matrix.xlsx; Figure5/stage2_prediction_matrix/.

### 2026-12-14 — m75 simple binding (raw reads near the TSS, no peaks, no ABC) vs Perturb-seq response
- **Question:** Yuyang: "Can we not use the ABC modeling but instead our simple binding data?" and "why is every correlation tiny?". Spearman rho per TF (63 TFs) between HITAG read 5-prime ends within +-1 / 10 / 50 kb of the TSS and signed z or |z|, with and without adjustment for OmniATAC in the same window; TF swap (200 draws) as m74; split-half noise ceiling (20 splits, NTC cells split too). Spec `3224135` before numbers; jobs 13200195, 13200196, 13200197, figures 13213750.
- **Result:** rho with signed z is larger than with ABC (median 0.024 / 0.087 / 0.115 for 1 / 10 / 50 kb vs 0.008) but equal to the swap (0.025 / 0.083 / 0.115), and positive, not negative as expected. |z|: 0.012 / 0.013 / 0.010, also at the swap level. Median ceiling at +-10 kb 0.43 (signed) and 0.23 (|z|), so noise limits rho but does not explain its size. Response halves agree 0.21 within a TF and 0.19 between TFs; binding halves 0.37 and 0.37 (+-10 kb, read depth not matched): most of the repeatable signal is shared by all TFs. NRF1 alone departs from the swap in both expected directions (signed -0.023 vs 0.083, |z| 0.054 vs 0.014, both p 0.005, the smallest p of 200 draws; does not pass correction for 63 TFs). CHAMP1 also departs, but its response does not repeat between halves.
- **Files:** regulatome/m75_simple_binding_correlation/out/simple_binding_correlation.xlsx; Mac perturbseq_matrix/stage2_ml/simple_binding_correlation.xlsx; Figure5/stage2_correlation_simple/.

### 2026-12-11 — m74 binding strength vs Perturb-seq response, correlation (no cutoffs)
- **Question:** Yuyang: "we could do a correlation instead". Spearman rho per TF between our binding scores (ABC sum, strongest peak signal, linked peaks, ABC sum by ChromHMM class P / E / R / O, P + E - R) and signed z or |z|, on linked genes and on all genes; bootstrap over genes and a TF-swap reference (another TF's z, 200 draws). Spec `8f96d0c` before numbers; full run job 12862710, figures 12865241.
- **Result:** all pooled medians within +-0.05 and inside the swap range (peak signal vs signed z, linked genes: median 0.049, swap 0.049 [0.040, 0.058]); 6.4 % of TF x score cells beat the swap at p < 0.05 (about chance). Stronger binding goes with slightly positive z, not negative; R-class ABC on linked genes (10 TFs) median -0.116 vs swap 0.003, the wrong sign for de-repression. Any binding-response relation here is a property of the gene, not of the TF.
- **Files:** regulatome/m74_binding_response_correlation/out/binding_response_correlation.xlsx; Mac perturbseq_matrix/stage2_ml/binding_response_correlation.xlsx; Figure5/stage2_correlation/.

### 2026-12-11 — m72 ChromHMM class of linked peaks and direction of regulation; Stage 2 without RNA-seq
- **Question:** Yuyang dropped RNA-seq features from Stage 2 ("that's cheating") and asked whether the ChromHMM class of our bound elements, with HEK293T ATAC and H3K27ac, tells enhancer vs repressor binding and the direction of regulation. Spec `f05e8f8` before numbers; build 12860242, fit array 12860243 (24 tasks), summary 12861390.
- **Result:** strongest linked peak P 54.8 %, E 5.6 %, R 2.0 %, O 37.7 % of 183,470 links. Up share of linked responders at |z| >= 2: E 68 %, P 51 %, R 43 % (unlinked 51 %); a within-class swap of links between TFs gives the same (E 70, P 51, R 44), so the class marks which genes go up after any knockdown, not the TF's own direction; R links go up less, against de-repression. Stage 2 rungs ABC / +ChromHMM / +ATAC / +H3K27ac: test top 10 % precision 12.2 to 12.8 %; all-pairs at Stage 1 size 8.4 to 8.5 % (Stage 1 list 9.2 %); direction 56.7 to 58.3 % correct vs 58.1 % for the TF's unlinked-responder majority.
- **Files:** regulatome/m72_chromhmm_direction/out/stage2_chromhmm_direction.xlsx; Mac perturbseq_matrix/stage2_ml/stage2_chromhmm_direction.xlsx; Figure5/stage2_chromhmm/.

### 2026-12-11 — m64 Amendment 3: all-pairs precision-recall curves per model
- **Question:** Yuyang: "we should be comparing precision/recall for different models right?" (the main-frame curve only re-ranks Stage 1 links, so every rung ends at the Stage 1 list). Spec before numbers; ABC + RNA-seq fitted on all pairs as m64_fit task 16 (job 12853853, frozen settings); curves job 12853899.
- **Result (20 test TFs, 224,520 pairs, 18,467 |z| >= 2 targets, base 8.23 %):** at the Stage 1 list size (61,441 pairs) ABC only 8.43 % / 28.0 %, ABC + RNA-seq 11.46 / 38.1, ABC + RNA-seq + external 14.91 / 49.6, RNA-seq + external 14.88 / 49.5; Stage 1 list 9.17 / 30.5. Top of the ranking: RNA-seq + external ~72 % precision at 1 % recall, ABC only 16 %. ABC adds nothing on top of RNA-seq + external.
- **Files:** regulatome/m64_stage2_ml/out/all_pairs_pr_curve.xlsx; Mac stage2_ml_precision_recall.xlsx sheet All_pairs_PR_curve; Figure5/stage2_ml/stage2_all_pairs_precision_recall_curve_*.

### 2026-12-11 — m70 linked vs random genes at |z| >= 2; Amendment 1 target-rule sweep; Amendment 2 links per TF
- **m70:** per TF, share of linked genes that are |z| >= 2 targets vs expression-decile-matched unlinked genes (1,000 draws). 56 TFs: 30 higher, 23 lower, median +0.18 points; 8 of 43 testable TFs p < 0.05; 13 TFs subsampled (no p). NRF1 21.0 % vs 19.2 % random median.
- **Amendment 1 (job 12813990):** rules |z| >= 2, 2.5, 3, 4, 5, top 100 / 300 per TF. Expression-matched pooled ratio 1.007, 1.034, 1.070, 1.149, 1.237, 1.182, 1.081; margin-kept swap stays ~1 (0.97-1.02, p >= 0.30); own-promoter swap 1.034 at |z| >= 3 (p 0.036), otherwise ns. Bulk ChIP links of 7 TFs: swap 1.01-1.04 (p ~0.02-0.04); ours for the same 7 TFs 0.81-0.99.
- **Amendment 2 (job 12814113; user: too many links called?):** top 100 links per TF by peak strength raise precision / base rate to 1.46 (|z| >= 2) up to 5.3 (|z| >= 5) and linked / random to 1.15-4.2, but the swap ratio stays ~1 except |z| >= 5 (1.25, p 0.015-0.045; 558 targets). Reading: strong peaks sit at genes that respond to many knockdowns; little TF-specific signal.
- **Files:** regulatome/m70_before_after_z2/out/ (before_after_z2_counts.xlsx with Cutoff_sweep, Cutoff_sweep_per_TF, Links_per_TF; cutoff_sweep.xlsx; links_per_tf_sweep.xlsx); Figure5/stage1_z2/.

### 2026-12-11 — m71 benchmark alternatives gathered
- **Question:** Yuyang: is Perturb-seq a good benchmark, substitutions? "Can you gather some for me?"
- **Result:** processed files only, 305 files / 275 MB in XuLab/data/benchmark_alternatives/ (ENCODE HEK293 IDR peaks 7 TFs; ChIP-Atlas 293/293T peaks 18 TFs; GEO processed tables; curated CollecTRI / DoRothEA / TRRUST and KnockTF panel subsets). HEK293/T binding in hand for 21 of 79 TFs (16 of 63); HEK293/T perturbation expression tables only for EZH2 and ZNF507. Codebook PBM / GHT-SELEX is in vitro and not counted. Large files (832 GB, mostly ENCODE BAM / bigWig) listed, not downloaded; KnockTF site unreachable (502).
- **Files:** regulatome/m71_benchmark_alternatives/ (fetch.py, gathered.py, manifest.tsv, what_we_gathered.tsv; f6224c3); Mac perturbseq_matrix/benchmark_alternatives_inventory.xlsx.

### 2026-12-11 — m67 Amendments 6 and 7: per-TF shift and large effects
- **Amendment 6:** per-TF median fold change of the knockdowns 0.956x (TF range 0.929-0.986) vs control draws 0.995x (0.945-1.036); the neutral line for fold change is the TF's own median, |z| is unaffected. Figure fc_cutoff_raw_vs_centred_with_shift.
- **Amendment 7:** why no fold change > 2: large-effect pairs among expressed genes under definitions (a)-(d), by control-expression decile; on-target knockdown median 0.51x (a) / 0.38x (d). Figure fc_large_effects_expressed_genes; numbers in fc_cutoff_distribution.xlsx.
- **Files:** regulatome/m67_fc_cutoff_distribution/; Figure5/stage1_fc50/.

### 2026-12-11 — m69 TF-specific response side check (null)
- **Question:** do Stage 1 links say which TF regulates a gene once gene responsiveness is removed? Benchmark unchanged (|z| >= 2). Spec with declared readings 00b36a2, script 024480f, job 12806237.
- **Result (declared reading: no TF-specific signal):** the margin-kept swap (TF list sizes and gene link counts kept) gives in-both 17,820 observed vs 17,968 null (0.992x, p = 0.98); the within-gene CMH OR 1.067 (1.046-1.087) sits below its own swap null 1.084. Linked minus unlinked |z| percentile within TF -0.0001 (-0.0016 to 0.0015). Null in every link type, peak-strength top N, and without the broad TFs. Bulk ChIP for 7 TFs: 1.009x, p = 0.038 (weak, inconclusive); our links for the same TFs 0.993x, p = 0.78. Gene-level Stage 2 scores correlate 0.91-1.00 between TFs (benchmark |z| itself 0.09). Residual label: Stage 1 1.066 vs control draws <= 1.033, but the RNA + external model also scores 1.086 on it (dev), so it still carries non-TF-specific structure.
- **Reading:** the 1.07x Stage 1 enrichment is explained by which genes and which TFs have many links, not by pairing. Consistent with m14 (Mantel rho -0.04) and m18 (real minus swapped TF +0.0002).
- **Files:** regulatome/m69_tf_specific_response/out/tf_specific_response.xlsx.

### 2026-12-11 — Perturb-seq benchmark back to |z| >= 2
- **Context:** after m67 Amendments 3-5 (|z| is 2.1x chance and reproduces between cell halves; fold-change rules are inflated by low-expression genes), Yuyang: "do |z| >= 2 then, what are the precision/recall for the stage 1 and stage 2?"
- **Change:** benchmark = |z| >= 2 (m23 z, top-25 % cells; 63,954 targets, median 873 per TF). Replaces the centred 1.25x choice of 2026-12-09. Stage 1: precision 9.71 % / recall 27.86 % (test 9.17 / 30.51, base 8.23 / 27.37). Stage 2 (m64, label z2) test top 10 % of links: ABC only 12.19 %, ABC + RNA + external 27.52 %, RNA + external 27.75 %; all pairs at Stage 1 size 14.91 % / 49.60 %.
- **Files:** regulatome/m64_stage2_ml/out/stage2_ml_precision_recall.xlsx, regulatome/m57_stage1_q_cutoff/.

### 2026-12-09 — Perturb-seq benchmark set to centred fold change 1.25x (m68; m64 Amendment 2)
- **Context:** Yuyang chose on the decision card: "Centred, 1.25x up or down" (after m67: global downward shift of all knockdowns, chance reference, split-half reproducibility).
- **Change:** target = fold change divided by the TF's median over its 11,228 genes is >= 1.25 or <= 1/1.25. Replaces the literal and symmetric 1.5x rules; Stage 2 (m64) main label is fc125_centred. Stage 1 on it: 98,222 targets (median 1,368 per TF), 24,988 in both, precision 13.62 % (base rate 13.89 %), recall 25.44 % (share linked 25.94 %); test TFs 16.83 % / 27.90 %. Stage 2 test (scored once), top 10 % of links per TF: ABC only 17.98 %, ABC + RNA + external 25.72 %, RNA + external 26.13 % (base 16.51 %); ABC adds nothing. Split-half repeat share for this label is 1.12x its independence level, below control-cell noise pairs (1.22x): gene-level calls are noise-dominated (m67 Amendment 2).
- **Comparison (m67 Amendment 3, nothing adopted):** on the same control-cell draws, |z| >= 2 is 2.1x chance (30,422 by chance vs 63,954) and its knockdown halves repeat 2.42x independence vs 1.01x for control halves; at the size of centred 1.25x (|z| >= 1.737, 98,222 targets) |z| is 1.77x chance, ratio 1.74 vs 1.00, Stage 1 precision 14.70 % / recall 27.46 % vs 13.62 / 25.44 for centred 1.25x. Fold change is inflated by low-count genes; z absorbs that noise.
- **Amendment 4:** centred FC 1.25x AND |z| >= 2: 40,658 targets, 1.77x chance, halves ratio 1.92 vs control 1.10, Stage 1 precision 5.76 % (base 5.75 %); FC 1.5x AND |z| >= 2: 7,911, 1.45x chance. By control-expression decile, chance pass rate for centred 1.25x falls from 16.4 % (lowest) to 1.5 % (highest) while |z| >= 2 stays ~4.3 %: the fold-change noise sits in low-expression genes, confirmed directly.
- **Amendment 5:** Stage 1 by control-expression decile: under |z| >= 2 the links are 1.04-1.08x enriched for targets in every decile (deciles 9-10: 1.062 vs chance calls 1.011; |z| >= 3 deciles 9-10: 1.14 vs 1.02); enrichment does not grow where the benchmark has signal. Per TF in deciles 9-10: median 1.061, 34 of 56 TFs above 1. Links favour expressed genes only mildly (11.2 % of links in decile 10 vs 9.6 % in decile 1).
- **Files:** regulatome/m68_stage1_fc125_centred/, regulatome/m64_stage2_ml/SPEC.md (Amendment 2).

### 2026-12-09 — Fold-change cutoff distribution (m67); literal 50 % rule too strict
- **Context:** Yuyang on the literal rule (1,859 targets, median 10 per TF): "That's too little right? Can you get me a distribution so that I can judge on the cutoff".
- **Result:** log2 fold change over 707,239 TF x gene pairs: 1-99 % = 0.635x-1.349x, median 0.959x (whole distribution shifted down, so down calls outnumber up ~3:1); linked pairs follow the same curve. Median targets per TF (up / down): 1.2x 545 / 2,024; 1.25x 277 / 1,299; 1.3x 136 / 848; 1.4x 37 / 299; 1.5x 10 / 97. Recall stays 23-29 % at every cutoff. m66: literal targets replicate in only 5.5 % between random cell halves (|z| >= 2: 16 %). m64 |z| >= 2 summary fixed (TF set undefined for that label). Chance reference (control cells drawn with each knockdown unit's cells per lane, 10 draws): up calls never exceed chance (1.3x: 136 real vs 213 chance per TF); down calls exceed chance 2-2.7x from 1.2x on (1.3x: 848 vs 346); literal rule 10 vs 15 by chance. Amendment 1 (global shift): all 63 TFs have median fold change 0.93-0.99x (chance draws 0.995x); knockdown top-25% cells carry ~15% more UMI and ~5% more genes than lane-matched controls (genes ratio vs shift rho 0.35). After centring each TF on its median, up and down both exceed chance ~1.2-1.4x (1.25x either: 1,368 vs 1,003 per TF; split-half reproducibility 31 %); the raw down-only excess was mostly the shift. No cutoff adopted yet.
- **Files:** regulatome/m67_fc_cutoff_distribution/ (SPEC.md, m67.py, m67_noise.py).

### 2026-12-07 — Perturb-seq benchmark changed to fold change 50 % (replaces |z| >= 2)
- **Context:** Yuyang (PI suggestion): "let's instead use 50% up-regulation and 50% down-regulation"; then "No we want this, I think that is very reasonable, the original one is not good, the main problem will be the fact that why our ABC modeling being so bad".
- **Change:** Perturb-seq targets = fold change >= 1.5x up or <= 0.5x down (mean CP10k in the top-25 % sgRNA cells vs GEM-weighted NTC, pseudocount 0.1, m50); symmetric (down <= 1/1.5x) and |z| >= 2 reported beside it. Stage 2 (m64) main label switched to it (Amendment 1); m65b adds the fold-change table and a per-gene CV to m65_fc15_cv; m66 diagnoses the low precision (reproducibility, expression, promiscuous genes, list overlap, link type and distance, per-TF covariates, bulk ChIP).
- **Files:** regulatome/m64_stage2_ml/SPEC.md, regulatome/m65b_fc50_table/, regulatome/m66_abc_diagnosis_fc50/.

### 2026-12-07 — Regulome Stage 1 closed; Stage 2 redefined as the ML model (m64)
- **Context:** Yuyang fixed the Stage 1 settings and moved to Stage 2: "Yep we can use |z| >=2 as the cutoff, and let's move to stage 2: Machine learning with external information".
- **Change:** Stage 1 closed on links = lab MACS2 peaks q <= 0.05, promoter + ABC + 10 kb; Perturb-seq targets = |z| >= 2 (m23 z, top-25 % sgRNA cells, 63 TFs, 11,228 genes). Stage 1 numbers (m57 report_q05): 183,470 links, 17,820 in both, precision 9.71 %, recall 27.86 %. Stage 2 is now the ML model built on the Stage 1 ABC result plus external data (bulk HEK293T RNA-seq from GEO GSE197081 / GSE135505, ATAC, H3K27ac, Hi-C/ABC, gene annotation); this replaces the 2026-11-18 definition (coordinated binding). Motif, coordinated binding and co-binding are Stage 3. Final test TFs = split_v1 held-out TFs among the 63 (20), scored once.
- **Files:** regulatome/m64_stage2_ml/SPEC.md; data/rnaseq_hek293t/.

### 2026-11-11 — Figure 5 Step 2 Regulome model with Perturb-seq train/test separation (m7_step2): null on both targets
- **Context:** Fit the Regulome model (elastic net, LightGBM, small network) on train and validation chromosomes only, with a declared rule (SPEC.md section 7), train-only centring, two reference predictors, and pseudo-TF and mis-paired controls. Canonical Hi-C ABC links are primary; power-law is the sensitivity arm.
- **Change:** regulatome/m7_step2/: chromosome gene split and 5 TF folds, committed with sha256; features for raw and imputed binding on both link sets; 3,108 fits; freeze 203c542 (Amendment 5); test scoring once (jobs 8864797-8864801).
- **Outcome:** Primary arm (raw binding, canonical links, Arm 2, train-centred, 76 TFs, by-gene split): no model shows binding signal. Elastic net knockdown-only primary +0.00083 [-0.00292, 0.00456]; LightGBM +0.00041 [-0.00252, 0.00347]; network -0.00556 [-0.00914, -0.00225]. The by-TF split is null. The adopted model is the linear one. Expression: rung-3 gain over rung 2 is null for all three models (elastic net -0.00436 [-0.01273, 0.00438]). The power-law sensitivity arm is null on both targets. Imputed binding is reported beside the verdict and does not enter it.
- **Files:** regulatome/m7_step2/ (SPEC.md, README.md, per_tf_test.tsv, pooled.tsv, ladder.tsv, decision.tsv, decision_expr.tsv, adopted_weights.tsv).

### 2026-11-11 — Canonical ABC vs Perturb-seq: null; Hi-C dump bug found
- **Context:** Yuyang asked to be sure we apply the basic literature ABC and test whether ABC-called TF targets overlap Perturb-seq responders.
- **Change:** regulatome/m2c_abc_canonical/: audit of canonical vs m2_abc vs m2b; ABC v1.1.2 run through its own Snakemake workflow (MACS2 candidates top 150k, ATAC x H3K27ac, Hi-C + power-law arm), per-TF targets from lab MACS2 peaks (q <= 0.05), Fisher overlap with top-5% responders, matched-element and ATAC-top-N nulls. Found that m2_abc/dump_hic.sh wrote an empty value column, so every earlier Hi-C arm silently used the power-law; fixed dump and reran.
- **Outcome:** Build: 142,706 candidates, 109,421 links (Hi-C) / 83,549 (power-law). Overlap: Arm 2, 66 TFs, Hi-C median OR 1.012, 59% > 1 (p 0.18), no better than matched null (50%, p 1.0) or ATAC top-N, BH hits 0; power-law median OR 1.042, 62% (p 0.064), BH hits NRF1 and E4F1 only. Peak-based ABC targets are not TF-specific for knockdown responders. Power-law results earlier in the project are unaffected by the bug; Hi-C follow-ups in m2b were redone (no adopted change).
- **Files:** regulatome/m2c_abc_canonical/ (SPEC.md, AUDIT.md, README.md), regulatome/m2b_abc_k27ac/README.md.

### 2026-11-10 — Per-TF reproducibility vs an uninformative-list null (repro_v1)
- 38/79 clear an uninformative-list null; 20 at d >= .04, all in the deepest third; below ~5,000 cells 0/52 reach the tier; README ee1a2df.

### 2026-11-10 — Fig 2 QC: sc vs bulk 6x6 shows CTCF-specific agreement only (correction)
- **Context:** Fig 2 QC asks whether raw sc tracks match their own bulk ChIP reference better than the others for 6 bulk references (CTCF, MAZ, ZBTB7A, ZIC2, ZNF282, ZNF777; NFYA dropped, K562). Our cells are HEK293T; the ENCODE references for MAZ, ZBTB7A, ZIC2, ZNF777 are HEK293 (eGFP-tagged), ZNF282 is HEK293T, CTCF is a 2-of-3 mix of HEK293 and HEK293T. Scripts are in `downstream/fig2_qc/`, outputs in `results_293T_analysis/fig2_qc/`.
- **Correction:** Earlier notes called the summit-group Pearson 6x6 at ZNF777 depth a "diagonal". That was overstated.
  - Only CTCF is visibly on the diagonal (r = +0.45).
  - The other own-reference cells are the same size as off-diagonal noise: ZIC2 +0.10, ZNF282 +0.10, ZNF777 +0.03, ZBTB7A 0.00, MAZ -0.11.
  - The permutation test (p = 0.006 for all 6; 0.033 without CTCF; held-out chromosomes 0.015 and 0.083 without CTCF) measures a mean own-vs-other shift that CTCF drives.
- **Decision:** Describe the panels as CTCF-specific agreement plus sc-bulk agreement at shared sites, not a panel-wide diagonal. No row or column normalisation that would manufacture a diagonal. Recommended panels were re-rendered with neutral titles (`fig2_recommended_panels.py`).

### 2026-11-10 — Regulome ABC with H3K27ac (m2b): no gain on the dev Perturb-seq benchmark
- **Context:** Yuyang asked to bring H3K27ac into the ABC activity. We have no HEK293T histone data; ChIP-Atlas HEK293T WT H3K27ac SRX18002015/16 (GSM6672008/9) was chosen; GSE246314 is not in ChIP-Atlas.
- **Change:** regulatome/m2b_abc_k27ac/: ENA fastq -> bowtie2 hg38, proper pairs MAPQ>=30, markdup -r (74.9M reads merged); ABC v1.1.2 rerun exactly as m2_abc power-law with --H3K27ac (activity = sqrt(ATAC x H3K27ac)); old-vs-new link comparison; m6_improve grid6 scoring on the 52 dev TFs only (held-out spent) for binding x ABC and binding-only over old and new links, with element-count / pooled / ATAC controls on each link set.
- **Outcome:** Signal is sound (Spearman 0.86 vs ChIP-Atlas bigWig, FRiP 0.29 in GSE246314 peaks). Links 104,071 -> 98,544 (Jaccard 0.70), shifted from distal_active to promoter elements; top non-self element changes for 27% of genes. Benchmark: new - old Wspec (Arm 2) -0.08 [-0.21, 0.06] for x ABC and +0.02 [-0.34, 0.39] for binding-only; inside Monte Carlo noise, controls as high. Standing default (binding-only over old links, list e) kept. Follow-ups (m2b_abc_k27ac/followups/: Hi-C 5 kb contact with and without H3K27ac, H3K27ac-only activity, ABC thresholds 0.01 / 0.05; 9 link sets) also give no gain beyond noise; best is ABC >= 0.01 binding-only +0.13 [-0.35, 0.56] over list e, and ABC >= 0.05 hurts. The limit is TF-specific binding signal, not linking. Dev-set tuning only, not confirmed.
- **Files:** regulatome/m2b_abc_k27ac/README.md.

### 2026-11-10 — Full-matrix, sign and edge-sign checks all null; testability diagnostic; no paired RNA
- **Context:** After the held-out FAIL and v8 freeze (2026-11-09), Yuyang asked for a full-matrix comparison and a signed (activator/repressor) Regulome. All checks below are DESCRIPTIVE (held-out set spent).
- **Change:** regulatome/m6_improve/: SPEC_MATRIX.md, SPEC_SIGNED.md; matrix_v1/ (matrix_compare.py, matrix_mispaired.py; Correction 1 declared before output read: mis-paired S as the double-centred primary control, uncentred element count secondary); signed_v1/ (canonical source A sign table + readout write-up, machine-built rc79 table for comparison, annotation comparison, high/medium-only scoring rule); signed_v1/edge_sign_v1/ (per-edge sign from ChromHMM state + repressive/activating co-binding, rule and Amendment 1 committed before any signed z was read); validation_programme_summary.md.
- **Outcome:** (1) matrix_v1: per-TF Spearman of our score vs knockdown z over all linked genes is ~0 (median |rho| < 0.005) in every variant; a TF's own score does not beat another TF's (mis-paired) score after double-centring; S_v8 = S_abc (paired difference ~0.001, CI spans 0). (2) Sign annotation vs knockdown direction agrees at chance (25/45; an independent readout over v8 targets gives 24/45, 10/22 high-confidence); 39/76 TFs uncalled. (3) Edge-sign layer v1: no gain over the constant per-TF sign or over random signs with the same marginals (Arm 2 model − random +0.002 [−0.008, 0.012]); the 90th-percentile co-binding flags hit ~80% of v8 edges for both marker sets, so edges mostly inherit the TF baseline. (4) Testability diagnostic: only E4F1, NME2 and XPA are testable on both axes (binding-list split-half Jaccard median 0.107, knockdown ceiling median 0.10, r = +0.04 between them). (5) No paired RNA exists for the HITAG data on Longleaf (DNA libraries only; Ren-lab pipeline paths suggest any RNA arm would be upstream at UCSD; Yuyang confirmed none).
- **Files:** regulatome/m6_improve/{SPEC_MATRIX.md, SPEC_SIGNED.md, matrix_v1/, signed_v1/, validation_programme_summary.md}.
- **Addendum (2026-11-10):** Edge-sign layer v2/v3: v2 stopped at its pre-declared flag-rate gate (54.7%) before any knockdown data were read. v3 (stricter flag, declared 5e176d0) is informative but null against random signs, and for Arm 1 activators it is worse than the constant TF-class sign (−0.040, CI excluding 0). Reason: 81% of elements are in active states, so state plus co-binding approaches a constant 'active' call that overrides TF identity (repressor-baseline TFs receive 74% activating genes). Finding: element state cannot override what the TF is; direction belongs to the protein, not to the neighbourhood it sits in. Both of today's ideas, network borrowing and sign from element context, were tested and answered.

### 2026-11-09 — Regulome gene layer tuned against Perturb-seq; held-out FAIL; manifest v8 frozen
- **Context:** B6 (third declared Perturb-seq read) showed the binding × ABC core beats accessibility-only but loses to binding-only on Arm 2. Yuyang lifted the validation-only rule: the HEK293T X-Atlas/Orion knockdowns become a development benchmark. B7 (HCT116 confirmation) was staged but dropped before any download or read.
- **Change:** regulatome/m6_improve/. TF-level split split_v1.tsv (52 development / 24 held-out, ceiling-stratified, NRF1 in development), sealed before any grid result. Grids 1–6 on development TFs only; objective changed after grid 2 to ceiling-weighted own-vs-other-KD specificity, with element-count, pooled other-TF and ATAC controls (SPEC.md); learned model (model1) and element-level pooled normalisation (grid5) tried. Network borrowing across TFs (SPEC_NETWORK.md, net1b): kNN5 / dense co-binding + complex edges vs uniform pooling and degree-preserving swap, fixed and reliability α.
- **Outcome:** ABC weighting is harmful to the gene score; ATAC × ABC scores below random genes; a plain ±100 kb distance window matches the linked-element machinery (dev lead over ABC-sum about +0.4, not over element count). The raw B6 effect is mostly generic responsiveness (no-binding controls score as high). Network borrowing: co-binding and complex edges carry no detectable shared knockdown response vs uniform pooling and the degree-preserving shuffle; weak TFs do not gain. Held-out single scoring (job 8702375, commits 20fde83, 46bae6f): FAIL, the pre-declared null — win100k Arm 2 Wspec −0.14 [−0.75, 0.51], margin over element count −0.34 [−0.88, 0.20]; controls score higher. Frozen as manifest v8 (regulatome/r6_v8/): binding-only over ABC links (B6 list e), 79 TFs; window variant not adopted; held-out set spent. Methods: benchmark-tuned on 52 TFs, not confirmed on 24 held out.
- **Files:** regulatome/m6_improve/ (SPEC.md, SPEC_NETWORK.md, split_v1.tsv, grid1–6, model1, net1b, heldout_v1, heldout_result.md), regulatome/r6_v8/.

### 2026-11-06 — TF groups by shared co-binding pairs/cliques; clique location
- **Context:** Ask whether groups of TFs share Cicero pairs/cliques beyond depth, and where cliques sit.
- **Change:** cobinding/tf_groups/: degree-preserving (curveball) null keeping TF depth, pair popularity and library
  stratum; Leiden groups; STRING/CAP-SELEX/ChromHMM/GO tests vs depth-matched random groups; clique-vs-node location
  with local-density matching; WT Hi-C compartments at 100 kb; GO files in data/go.
- **Result:** Sharing structure = library quality + depth; core vanishes at top-1,000 depth matching; no STRING/CAP-SELEX
  signal; clique chromatin preferences mostly explained by local node density. See cobinding/tf_groups/README.md.

### 2026-11-02 — AF3 check of the Boltz hits; R1 TF-TF network frozen; R2 targets propagated
- **Context:** the Boltz-2 screen (below) gave 71 strong pairs, but several were construct- or
  seed-dependent. Before freezing the TF-TF layer, the 38 Boltz hits worth keeping were re-folded
  with the Longleaf AlphaFold3 install (module `container/alphafold/3.0.1`, UNC central weights,
  full-length UniProt canonical sequences, 5 seeds).
- **Change:** `complex_screen/af3_local/`. Controls first: EZH2-SUZ12 strong 5/5 seeds (ipTM 0.71,
  ipSAE 0.77); RBBP7-SRCAP none (needed a 128 GB rerun). Then the 38 pairs (20 strong/changed +
  18 complex_weak).
- **Outcome:** AF3 strong 4, weak 8, none 26 → Boltz over-calls. Strong: MLX-SREBF2 (ipTM 0.45,
  ipSAE 0.57, 5/5; the only pair strong in Boltz trimmed + Boltz full-length + AF3), NEUROD4-SREBF2
  (NEUROD4 not expressed), HOXC4-RBBP4 (3/5), MTF2-RBBP4 (1/5). AF3 supports none of the complex
  edges (DR1-THAP6 none despite Boltz full-length strong 3/3; RBBP4-RBBP7 none, paralogs).
  EZH2-MTF2 dimer: no contact (ipSAE 0); EZH2-SUZ12-MTF2 trimer: SUZ12-MTF2 0.42/0.39 5/5, EZH2-MTF2
  0/5, i.e. bridged by SUZ12. Superposition checks: MLX-SREBF2 on MYC-MAX (PDB 1NKP) Cα RMSD 0.95 Å
  over 110 residues (supports the bHLH-ZIP fold, not the partnership); MTF2 on SUZ12 sits on a
  different surface from its paralog PHF19 in PDB 6NQ3 (2/20 contact residues shared) → AF3
  interface likely wrong despite confidence.
- **Freeze rulings:** Boltz-only/trimmed-only edges → weight 0; AF3-strong MLX-SREBF2, HOXC4-RBBP4,
  MTF2-RBBP4 = physical-only w 0.5; NEUROD4 edges w 0 (not expressed); DR1-THAP6 → complex_weak
  (af3_none); DR1-HOXC9 → co-localized; Boltz "none" on known pairs = no information.
- **Frozen R1** (`regulatome/r1_tftf/r1_final_classes.py --freeze` → `r1_tftf/v2_final/`,
  `frozen_manifest.sha256`, 205 files, sha256 `735357ff…593f`): complex 4 (EZH2-MTF2, WIZ-ZNF644,
  PCGF6-RBBP4, RBBP4-RBBP7), DNA-guided 1 (FOXK1-MLX), complex_weak 20, physical-only structure 60,
  physical-only DNA 2, physical-only weak 97, co-localized 231, STAG2-wrap 11, none 2,655;
  30 pairs carry weight > 0.
- **Propagation** (`regulatome/r2_targets/propagation/`): 17/79 TFs gain targets (median 934 genes;
  sparse gainers CHAMP1 EPAS1 FOXK1 HOXC4 HOXC9 MSX2 PCGF6 SREBF2 THAP6). Locally supported 17%
  overall, but module members are circular by construction (22-35%) and pair-transferred lists
  only 7-9% vs ~5% chance.
- **After the freeze:** user asked whether this much cis-regulation is too little → a third
  transfer class "cis-coordinated" (Cicero excess + a second co-binding metric ≥ 0.90; loop-supported
  w 0.5, plain w 0.25) was approved for a re-freeze (manifest v2). The re-freeze is PARKED:
  `r2_targets/r2_cis_v2.py` fails because 61/79 TFs lack rows in the shared-edge matrix (treat as
  zero shared edges on restart). Ablation arms (promoter-only, imputed residual, blend) are built in
  `regulatome/m4_validation/arms/` but not hashed. v1 manifest untouched.
- **Rule kept:** X-Atlas/Orion Perturb-seq is used only to compare against the frozen output; no KD
  file has been read. Validation plan (stream 223 HF parquet batches, 74 testable TFs) waits for
  manifest v2.

### 2026-11-01 → 11-02 — Composite-motif test for complex pairs: not detectable at sc depth
- **Context:** PI asked for a novel-complex example supported by correlation + shared motif + AF3.
  Earlier layer-3 pilots were negative, so a rank-free "reverse" test was designed: define elements
  by sequence, then measure the pair's co-binding residual.
- **Change:** `complex_screen/composite_motif/`. Calibration on CTCF (union-ATAC elements with vs
  without MA0139.2). Pair test = composite (motif A + B ≤ 50 bp) vs single-motif elements within
  expected-read bins, bootstrap CI, pass needs product AND min residual. Pairs: FOXK1-MLX
  (pre-registered CAP-SELEX config), MLX-SREBF2, DR1-THAP6 (THAP1 proxy), WIZ-ZNF644; negative
  control RBBP7-SRCAP. Last exploratory run: trend of co-binding residual over composite-score
  deciles (`trend_exploratory/`).
- **Outcome:** CTCF fails the pre-specified 1e-4 test; passes only post hoc with read-bin matching
  and dose response (1e-5 1.07×, 1e-6 1.16×, 1e-7 1.20×), and shows no monotone trend. No pair
  passes: MLX-SREBF2 only 15 composite elements (product 0.80, CI 0.37-1.21); FOXK1-MLX 0 elements;
  THAP1 proxy 0 hits; WIZ/ZNF644 have no usable PWM (Schmitges 2016 / CIS-BP unreachable). The
  negative control "passes" at the same 15 elements → small-n CIs untrustworthy.
- **Decision:** motif work stopped. Our reads give an honest negative (low power, does not rule
  out complexes); the motif leg for the PI cites CAP-SELEX / literature. EZH2-MTF2 CpG test
  (`complex_screen/jie_motif/`, MTF2 EH domain binds CpG): co-bound CpG o/e 0.46 = matched, ratio
  0.99 → negative.

### 2026-11-01 → 11-02 — PI requests: complex count table, worked complexes, Hi-C clique triangle
- **Counts** (`complex_screen/complex_counts/`, normalized all-elements ChromHMM SpQN percentile):
  known 13 (STRING/CORUM + literature pairs ZNF512B-RBBP4, ChAHP, WIZ-ZNF644), 3 recovered at
  pct ≥ 0.90 (MAZ-ZNF143 0.97, EZH2-MTF2 0.96, WIZ-ZNF644 0.94); recently revealed = CAP-SELEX
  pairs only (FOXK1-MLX, MLX-MSX2, HOXD10-SREBF2); novel AF3-supported 2 (MLX-SREBF2, HOXC4-RBBP4).
  NuRD fails on the corrected matrix (0.50): the old "NuRD confirmed" came from RBBP4-RBBP7
  paralog correlation (MBD3 pairs 0.34-0.66).
- **Examples:** known = EZH2-MTF2 (corrected pct enh/repr/Polycomb 0.93/0.94/0.96, within local
  cluster 0.77/0.84/0.90); novel = MLX-SREBF2 (0.78/0.44/0.81; local 0.56/0.44/0.73; the raw
  repressive signal was accessibility). MLX-SREBF2 was tested in CAP-SELEX and NOT called; no
  co-binding edge. Raw Wang-style ChromHMM correlations are > 0.9 for nearly all pairs and their two
  blocks are exactly the 25/54 library split → only corrected values are reported.
- **Clique triangle** (`results_3d_model/clique_triangle/`, Mac): 1,903/49,823 cliques contain a
  loop-edge triangle; with ±20 kb anchor shift, min dot/donut ≥ 1.5 in 89 vs 13 null. Chosen ETS2
  clique on chr1 (ACBD6 promoter / distal / LINC01732), dot/donut 2.21/2.26/2.18 at 10 kb. 66% of
  triangles are ETS2 cliques.

### 2026-11-01 — R2 direct targets for all 79 TFs; Boltz full-length retests
- **Change:** `regulatome/r2_targets/`. S(q,g) = Σ_e residual binding × power-law ABC × (1 + κ·Cicero),
  κ = 0/1. Direct list = top 1,000 genes by S (κ = 1 primary). Propagation sources = the specific
  TFs plus module pools (NuRD = MBD3 only; WIZ/ZNF644 broad-domain group = DR1 THAP6 CHAMP1 WIZ
  ZNF644 SRCAP; PRC2 core = EZH2 MTF2 PCGF6, flagged not_PRC2_enriched). Every source drops genes
  in the ATAC-only top 1,000 (`sources_atacfiltered/`).
- **Outcome:** tiers 7 specific / 33 accessibility-limited / 39 undetermined. List size tracks depth
  (specific median 7,998 genes with S > 0; undetermined 348; SETDB1 1; ZNF503 0) → use ranks. Top-500
  overlap with the ATAC-only list 4-33 (chance ~13) vs 114-205 uncorrected. κ barely matters
  (κ0/κ1 top-1,000 share 998-1,000). ZNF777 capped to 202 genes (shallow_source).
- **Bug:** RBBP4's Cicero output lives in `RBBP4_sweep_k50_i10000_s555`; fixed in R2. The Gate 1 v2
  RBBP4 raw+Cicero arm was probably skipped (noted in `gate1/v2_1/README.md`; ABC tier unaffected).
- **Boltz full-length retest of 6 trimmed-only complex edges (seeds 1-3):** DR1-THAP6 strong 3/3;
  DDIT3-XPA and DR1-HOXC9 seed-unstable; CBX1-ZNF507, DR1-ZNF746, ZNF143-ZNF512 lost.

### 2026-10-30 — Binned Gate 1, PRC2 library checks, repressive matrices: no Polycomb-shaped PRC2
- **Context:** ATAC-based ABC units discard reads in closed domains, so repressors (EZH2: 67
  scoreable genes) could be invisible at gene level.
- **Gate 1 v3 binned** (`regulatome/gate1/v3_binned/`; 10 kb, 50 kb, ReprPC domains, gene body
  ±10 kb; expected from panel + GC + mappability, no ATAC): binning does not expand the tier.
  Passes 10 kb 7 (E4F1 MBD3 MLX NFYA NME2 RBBP4 SOX4), 50 kb / gene body 3 (E4F1 RBBP4 SOX4), ReprPC 3
  (E4F1 MLX RBBP4); all ≥ 12k cells. Robust core RBBP4, E4F1; ZNF507 and ZNF777 fail every unit.
- **EZH2:** not shallow (3,970 cells, 258 reads/cell) but reproducible-not-specific; reads 10.0%
  active / 3.9% ReprPC / 86.1% other = panel median. ENCODE SUZ12 HEK293T peaks (ENCSR090ZDO):
  EZH2 rank 60/79, MTF2 50, PCGF6 57 (RBBP4 8, RBBP7 4). HOX clusters: PRC2 libraries 0.75-0.88× panel
  (`regulatome/hox_check/`). → PRC2 libraries carry a weak uniform accessibility signal, no PRC2
  occupancy. **Decision (user):** PRC2 stays a complex node on the TF-TF layer; its gene edges are
  flagged "not_PRC2_enriched".
- **Modules:** WIZ/ZNF644 broad-domain group (DR1 THAP6 CHAMP1 WIZ ZNF644 SRCAP, ± EZH2/MTF2) ranks 1-3
  of 21 vs depth+library-matched random pools on every unit → real module (do not call it
  PRC2-adjacent). Low-depth repressive set (SETDB1 NEUROD4 SOX12 ZNF79 ZNF606 ZNF777 ZNF581) and ChAHP
  (ADNP/HP1/CHAMP1, `regulatome/chahp_test/`) are NOT modules; HP1/ADNP libraries mildly H3K9me3-enriched.
- **Repressive ChromHMM matrices** (`regulatome/repressive_chromhmm_matrix/`, corrected version
  `repressive_chromhmm_corrected/`, same pipeline as the enhancer-element matrices): PRC2 EZH2-MTF2
  recovered on repressive elements (0.91-0.97) but equally on enhancers → not repressive-specific;
  repressive-only block = 16 low-library TFs (artifact). Repressor-subset matrix in
  `regulatome/repressor_matrix/`.

### 2026-10-30 — Worked example: HOXB8-RBPJ fails; MAZ-ZNF143 chosen
- HOXB8-RBPJ: SpQN pct 0.21-0.27; Boltz contact via the disordered HOXB8 N-terminus (61/87 contact
  residues at pLDDT 39) → rejected. **Decision (user):** MAZ-ZNF143 is the worked example (Pearson
  0.99/0.97, SpQN 0.99/0.97, pair-level module pass; no Boltz interface); MLX-SREBF2 kept as
  "promising, unconfirmed".
- All-pairs distal co-binding (`complex_screen/pilot_pairs/cobind_allpairs/`): raw obs/exp is
  depth-confounded (rho -0.82 with set size; median pair 3.6×) → report depth-matched percentiles
  (MAZ-ZNF143 79th, MLX-SREBF2 52nd, CTCF-STAG2 98th, RBBP7-SRCAP 20th).

### 2026-10-29 — Gate 1 v2/v2.1: a TF-level tier of 7; PRC2 and NuRD as module nodes; layer 3 negative
- **Context:** Gate 1 v1 passes (36/79) included shallow TFs such as NEUROD4 (not expressed).
- **v2** (`gate1/v2/`; GC + mappability covariates, single-donor null): 0/79 pass. Two causes: the
  single-donor null measures other TFs' biology, and at near-zero counts log((obs+.5)/(exp+.5)) is a
  covariate function, so shallow profiles reproduce and resemble each other (ZNF503 best-other for
  60/79).
- **v2.1** (user choice; `gate1/v2_1/`): v1 reproducibility AND deep-TF specificity margin > 0,
  count-aware residual (expected ≥ 5 per half). **Tier (frozen for design): RBBP4, NFYA, SOX4,
  ZNF507, MLX, E4F1, ZNF777.** EZH2, MBD3, XPA out (underpowered). CTCF and MAZ fail. Caveat: the
  tier overlaps the old deep "promoter hub" set.
- **Modules:** with RBBP4/7 removed, PRC2 core (EZH2 MTF2 PCGF6) and NuRD (MBD3) are distinct
  (+0.056/+0.066, 20/20, CGI-independent) → two module nodes. MAZ-ZNF143, HP1/ChAHP, MEF2, cohesin,
  G9a-WIZ, HES1-RBPJ = TF-TF edges only. leiden_1 (HOX/ZIC/SREBF2 group) = low-library, provisional.
- **Library batch:** 25 TFs put ~24.5% of reads in elements vs 16-19% for the other 54, with identical
  class profiles; this matches ChromHMM "Block A" → Block A is a library/batch split, not a complex.
- **Layer 3 pilot** (`complex_screen/pilot_pairs/layer3_v2/`; residual-selected distal elements, GC ×
  CpG-matched background, 20 shuffles): CTCF motif 45.8% vs 43.2% background, below all shuffles; no
  partner motif or spacing in any pair. → motif layer NEGATIVE at sc depth; Fig 4 motif evidence must
  come from CAP-SELEX + bulk.
- **Figures:** palette Option C "Continuity" adopted for all paper figures
  (`/mnt/project-files/palette/regulome_palette.py`, `rp.use("C")`).

### 2026-10-27 → 11-01 — Boltz-2 structure screen of all 3,081 panel TF pairs
- **Context:** PI's three-layer complex search for Fig 4: structure → correlation → motif. No AF3
  weights at the time → Boltz-2 2.2.1 (`envs/boltz`, `XuLab/complex_screen/`).
- **Calibration** (`regulatome/ppi_pilot/`, `complex_screen/calib/`): 8 known complexes vs 7 random
  pairs, ipTM/ipSAE AUROC 1.00; strong = ipSAE ≥ 0.3 & ipTM ≥ 0.4, weak = ipSAE ≥ 0.1. DNA-bound check:
  MYC-MAX (1NKP) 5/5 correct (1.2 Å); HOXB13 dimer (8BYX) top model wrong (13.6 Å) at ipTM 0.97 →
  confidence does not catch DNA placement errors.
- **Screen:** 3,081 heterodimers (+ homodimers), disordered regions trimmed (AFDB pLDDT ≥ 50), chains
  ≤ ~1,000 aa; array 7099032, low-memory settings. Final: strong 71, weak 108, none 2,902.
- **Artifacts found:** STAG2 hits = "STAG2-wrap" (semi-disordered partners wrap the HEAT surface /
  CES pocket; own class, no weight). hub_partner flag (ZUP1, STAG2, RBBP4, SREBF2, MSX2, MLX, ZNF746,
  ZNF282, EZH2, ZNF367): 58/71 strong hits involve one. MTF2-RBBP4 = trimming artifact.
- **Full-length rerun of 14 strong non-STAG2 hits** (`complex_screen/fulllength_check/`): robust 2,
  changed interface 5 (MLX-SREBF2 stays strong), construct-dependent/lost 7.
- **CAP-SELEX** (Xie 2025, supp. tables in `complex_screen/cap_selex/`): 19/79 panel TFs screened,
  95 panel pairs tested, 3 called (FOXK1-MLX, MLX-MSX2, HOXD10-SREBF2), no composite motif among them.
  The 92 negatives are annotation only (DBD-only in vitro), never a null.
- **R1 co-binding view:** STRING physical pairs sit at median pct 0.42-0.62 (known complexes are not
  typically at the top); cross-library pairs are lost (1/17) → complex edges come from structure +
  STRING; co-binding alone gives the "co-localized" class.

### 2026-10-26 → 10-28 — Regulome: target set, universe, binding layer fails, ABC wiring
- **Context (user, 2026-10-26):** main target = a TF regulatory network, the **Regulome**, from
  complex co-binding, Cicero networks and motifs, validated against X-Atlas/Orion HEK293T CRISPRi
  Perturb-seq. **Hard rule (2026-10-28):** Perturb-seq is only a final comparison; it never builds,
  selects, tunes or filters the model. Motifs = validation layer only.
- **Phase 1** (`regulatome/phase1/`): 74/79 TFs have significant on-target KD (fail EPAS1, NEUROD4,
  SRCAP, ZBTB40, ZNF606); data are on FigShare (350 GB h5ad) and HF `Xaira-Therapeutics/X-Atlas-Orion`
  (223 parquet batches). Paused until the network is frozen.
- **M0 universe** (`regulatome/m0_universe/`, GENCODE v46 in `data/gencode_v46/`): 159,965 active
  elements (≥ 2 kb tiled to ~1 kb); `elements_v2.bed` adds repressive classes (396,014 elements,
  362.9 Mb).
- **M1 binding FAILS sanity** (`regulatome/m1_binding/`): raw obs/exp median AUROC 0.49 vs 7 bulk ChIP
  (ATAC alone 0.87); most TFs have < 1 read per element. Repressive classes are below background for
  all TFs; no PRC2→Polycomb or HP1/SETDB1→heterochromatin signal. → element-level binding cannot come
  from our reads for most TFs; TF-specific signal exists only in aggregate for deep/motif TFs.
- **M2 ABC** (`regulatome/m2_abc/`, ABC v1.1.2, ATAC-only activity, power-law contact primary; WT
  GSE216399 Hi-C arm supplementary): 104,071 links over 19,807 genes, median 4/gene, distance median
  14.8 kb; Hi-C arm Jaccard 0.93.
- **Design** (doc "Regulome unified model design"): two-resolution Regulome (TF-level edges only for
  TFs passing an internal split-half specificity gate; others through modules), TF-TF backbone with
  co-binding and physical views, R2 target score, validation read once after freeze.
- **Gate 1 v1** (`regulatome/gate1/`): 36/79 pass raw × ABC, but all 16 TFs with ≥ 9.1k cells pass
  (depth-limited) and NEUROD4 passes → superseded by v2/v2.1 (2026-10-29). Imputed split-half leaks
  (one model per TF trained on all its cells) → imputed reported as "pass_not_independent".

### 2026-10-26 → 11-02 — 3D view of the chr16p11.2 hub and other Hi-C examples
- **Models** (`results_3d_model/`): PASTIS PM2 on WT Hi-C (10 kb) → Brackley-style TF-binding polymers
  (OpenMM) → hybrid with Hi-C loop restraints → Hi-C-first + TF model (last variant, user decision).
  Cicero edges are 3-10× closer than distance-matched pairs but ~1.0× vs bound, distance/class-matched
  pairs → no pair-specific effect. Hub figures (loop-edge "flower", 18 loop-edges) are illustration only.
- **Direct Hi-C test** (`results_3d_model/hic_hub_test/`): hub promoter bins 1.43× mutual contact vs
  TF-matched chr16 promoters (p = 0.001), but only 1.08× vs TF-rich bins in the same 1.8 Mb window.
- **SE candidate** (ROSE on ENCODE HEK293 H3K27ac, 342 calls, `results_3d_model/se_hub/`):
  chr19 SE_0027 1.76× vs matched (p = 0.004), but a dot test finds a clear dot for only 5/12 partners
  (3 none, 4 untestable) → modest example; re-screen vs keep vs drop awaits the user. 293T H3K27ac
  (GSE246314) only partly reproduces the call.

### 2026-10-21 → 10-28 — Cicero hubs, Hi-C loop support and complex co-binding re-check
- **Hubs:** promoter concentration of multi-TF hubs is a real feature (user + PI); Hi-C validates
  pairs but is not used as a filter. Exon-only signal at highly expressed genes (SERPINH1, DNAJB1,
  BRD4, RPS3) is a suspected cDNA-carryover / hyper-ChIPable artifact → use promoter/distal examples.
  Main example: chr16p11.2 promoter hub. TF × TF Jaccard shows blocks B1-B3; depth-matched top-1,000
  pairs keep only B2/B3 (cell-count bias). Browser tracks stay on raw coverage.
- **Complex co-binding:** per-domain enrichment correction confirms PRC2 (EZH2-MTF2), MAZ-ZNF143 and
  cohesin; NuRD does not hold (its +0.26 came from RBBP4-RBBP7). Slides use Pearson only.
- **Hi-C:** WT HEK293T map GSE216399, Peakachu loops at 0.7. Cicero: step 1 + 25 kb drop only.

### 2026-10-15 → 10-23 — Genome build, benchmarks, CTCF false positives, housekeeping
- **pmat is hg19** (re-verified, `results_293T_analysis/pmat_genome_check/VERDICT.txt`):
  `data/TF1000cells.pmat.mtx.rds` is hg19, everything else hg38; use
  `results_293T_analysis/tf_network_chrombert/inputs/pmat_bins_hg38.bed`. `run_cicero_cobinding.sbatch`
  and `run_cicero_two_stage.sbatch` default to the hg19 pmat. ChromBERT-style encoding dropped.
- **Chromnitron** (Bo Xia preprint; xujie's 43-TF predictions): imputed vs predicted shows no
  diagonal under any normalization (shared ATAC-driven component). AUROC vs bulk: imputed 0.89, raw
  0.64, ATAC alone 0.90 → imputed ≈ ATAC. Imputed vs raw AUPRC for the 7 TFs with bulk ChIP.
- **CTCF promoter false positives** (`ctcf_promoter_fp/`): the reported promoter-only set is empty in
  our data at ≥ 10 reads; best filter = require the CTCF motif (MA0139.2; AUPRC in ATAC bins 0.65 →
  0.73). CTCF is kept but not showcased (shallow; technique may impair CTCF).
- **Motifs:** raw Codebook run for the 11 rescued TFs with union-ATAC background
  (`motif_analysis/motif_raw_codebook/`, job 6083940).
- **Housekeeping:** `xujie_lab/293T_analysis` emptied; still-used outputs moved to
  `XuLab/results_293T_analysis/` and 19 scripts repointed. Lab share `data_share/293T_TF` (537 files,
  md5-verified) replaces the old Globus share. Fragment beds = single-end 5' ends, not Tn5-shifted,
  not deduplicated (~2.6% dups).

### 2026-10-25 — De novo on lab hg38 MACS2 peaks fails its controls: sc peaks carry no own-motif signal
- **Context:** the pmat de novo runs were invalid (Sep: hg19 coordinates on hg38 sequence) or
  accessibility-dominated (Oct 16 hg38-lifted rerun: AP-1/IRF/NRF1 bests, only GC/CpG-like
  candidates). Next route: de novo on the lab's hg38 MACS2 calls
  (`/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/`, p<0.01, no control).
- **Change:** `motif_analysis/denovo_macs2/`. Sites = summits with p<=1e-5, chr1-22/X, minus
  ENCODE blacklist, RefSeq coding exons/3'UTRs (cDNA carryover) and sites covered by strong
  peaks of >50% of the 79 TFs; top 5k per split, summit +/-50 bp. Discovery on odd chr + X
  (HOMER `-cpg` vs the TF's union-ATAC background, STREME vs GC-matched ATAC); candidates ranked
  by AUROC on held-out even chr (GC-matched pos/neg), TOMTOM vs HOCOMOCO v12 + Codebook + JASPAR,
  Codebook artifact flag. 34 still-motif-less TFs + CTCF/NRF1/NFYA/ZNF143/MAZ controls.
- **Outcome:** controls failed: own motif in the top 3 for 0/5 (NFYA rank 6; NRF1 94; MAZ 80;
  CTCF and ZNF143 never recovered). Every TF's best held-out AUROC was 0.55-0.63; top hits were
  Alu fragments (GCCTCAGCCTCC, TGGGATTACA) and SP/KLF GC motifs. Only "novel" candidates:
  4 GC/CpG-like motifs for RBBP4. The shared-site filter removed almost nothing (strong summits
  are covered by 1.7-7 TFs on average), so the accessibility wash is not the cause.
- **Diagnostic (`diag_controls.sh`, `out/diag/diag.tsv`):** own known motif, held-out AUROC vs
  GC-matched open chromatin. Bulk CTCF majority-2-of-3 peaks: **0.72** (evaluation works). sc
  MACS2 sites, whatever the selection (strict / top 2k by p / top 2k by fold / +/-250 bp):
  CTCF 0.39-0.47, NRF1 0.49-0.50, ZNF143 0.51-0.52, MAZ 0.48-0.50, NFYA 0.55-0.64. sc sites are
  13-25% Alu vs 2% for bulk CTCF.
- **Audit, all 49 TFs with a database motif (2026-10-26, `audit_own_motifs.sh`, `out/audit/`):**
  best own-motif AUROC on the strict sc sites is 0.44-0.55 vs open chromatin and 0.48-0.56 vs
  GC-matched random genome; only NFYA reaches 0.55-0.56. Bulk CTCF scores 0.72 / 0.78 the same way.
  The sc MACS2 sites carry no own-motif signal for any panel TF, not just the controls.
- **Artifact drop (2026-10-26, `audit_artifact_drop.sh`, `out/audit/artdrop/`):** removing sites that
  overlap an Alu or carry a FIMO hit (p<1e-5) to the 18 non-endogenous Codebook artifact motifs
  (NFI/SP-KLF/ETS/NR kept), from both foreground and backgrounds, changes nothing: own-motif AUROC
  0.49-0.55 vs genome, 0.43-0.55 vs open chromatin (NFYA best); bulk CTCF 0.77/0.72. Artifact
  motifs hit almost no sites (71 of 1.45M); Alu overlap removed 6-14%.
- **Dedup re-call (2026-10-28, `recall_dedup.sbatch`, `out_dedup/`):** 5 controls re-called with macs3, lab
  settings, reads deduplicated per cell (chrom + 5' end + strand + barcode). Dedup removes only 1-3% of reads
  (25% inside the old CTCF strong sites); CTCF strong summits 4.3k -> 2.5k. Own-motif AUROC unchanged:
  vs open chromatin CTCF 0.48, NRF1 0.49, ZNF143 0.51, MAZ 0.52, NFYA 0.55; vs genome 0.50-0.56;
  bulk CTCF 0.73/0.78. Duplicates are not the cause; not extended to the panel.
- **Decision:** the lab sc MACS2 peaks do not localise to TF motifs for most TFs, so no de novo
  candidate from them is taken forward. Next: score every known-motif TF's own motif the same
  way to find which TFs carry motif signal, and revisit the motif enrichment setup (Codebook
  artifact handling, controlled peak calls) before more de novo work.
- **Files:** `motif_analysis/denovo_macs2/{prep_sites.py,prep_sites.sbatch,run_denovo.sbatch,summarize.py,summarize.sbatch,submit_all.sh,diag_controls.sh,tfs.txt}`;
  results `motif_analysis/denovo_macs2/out/{summary.tsv,novel_candidates.tsv,sites/site_counts.tsv,diag/diag.tsv}`.

### 2026-10-12 — Housekeeping: TSV results out of git
- `.gitignore` now ignores `*.tsv` / `*.tsv.gz` (except `metadata/*.tsv` and `*_manifest.tsv`).
  TSVs already tracked stay tracked until removed with `git rm --cached`.

### 2026-10-09 — Cicero "Our Run" rolled out to the panel; 2 Mb window confirms RBBP4 loop enrichment
- **Panel run:** `slurm/run_ourrun_tf.sbatch` (array over `configs/ourrun_tfs.txt`, 78 TFs,
  RBBP4 excluded since its run exists) applies the RBBP4 "Our Run" settings (entry below) to
  every TF. Peak matrix is built per TF from the lab's MACS2 narrowPeak (q<=0.05) + fragment
  BED (`scripts/build_tf_peak_mm_from_macs2.py`; `build_tf_peak_mm.py` = generic variant), then
  Cicero 1 Mb → p<=0.05 on the RBBP4 Gaussian null (`RBBP4.perm.fitConns.para.txt`) → FDR<=0.05
  cliques → loop metrics + permutation. Outputs `work/ourrun_k50/<TF>/`, `results/ourrun_k50/<TF>/`.
- **Status (array 4433127, as of 2026-10-12):** 67/78 tasks finished; selected pairs per TF
  median ~1.1k, max ~135k; 7 tasks logged errors → check `logs/ourrun-4433127_*.err` and
  resubmit those indices. Using RBBP4's null for every TF is a shortcut; a per-TF null is the
  stricter follow-up.
- **RBBP4 2 Mb second search:** `run_rbbp4_window2mb.sbatch` reruns Cicero at a 2 Mb window
  (same k=50 / cap 10k / seed 555) and keeps pairs selected in BOTH windows (12,433 edges,
  359 cliques at FDR<=0.05). `run_rbbp4_w2mb_metrics.sbatch` scores them against Peakachu loops.
- **Loop-overlap slide table** (`hic/scripts/fill_slide_loop_table.py`, `run_rbbp4_slide_perm.sbatch`):
  locked loop definition ±30 kb, score>=0.5 (5 kb + 10 kb loops), optional drop of spans <=25 kb,
  500-draw same-chromosome permutation (cliques shifted as one block). Both-windows RBBP4 result:
  pair loop rate **16.0% vs null 9.4%**, cliques with >=1 loop-supported edge **43.5% vs 25.1%**,
  all edges supported **3.1% vs 0.8%** (all p=0.002, 0/500 null draws >= observed). With spans
  <=25 kb dropped: 16.1% of pairs, 40.8% of cliques with >=1 supported edge. The pairs are
  loop-enriched ~1.7× over a position-shuffled null even though most pairs are not loops.
- **Files:** `cobinding/slurm/{run_ourrun_tf,run_rbbp4_window2mb,run_rbbp4_w2mb_metrics,run_rbbp4_slide_perm}.sbatch`,
  `cobinding/scripts/build_tf_peak_mm{,_from_macs2}.py`, `cobinding/configs/ourrun_tfs.txt`,
  `hic/scripts/{fill_slide_loop_table,plot_cicero_loop_cliques,plot_pairs_vs_loops_chromosomes}.py`.

### 2026-10-07 — RBBP4 Cicero parameter sweep: k=50 / cap 10k / seed 555 chosen as "Our Run"
- **Context:** on the exact RBBP4 peak matrix/CDS, sweep the aggregation knobs (k, metacell
  iteration cap, seed; 1 Mb window, p<=0.05 shuffle null) and compare each to Dr. Wang's gold
  (17,450 pairs; 11,342 FDR<=0.05 edges; 355 cliques). `slurm/run_rbbp4_parameter_sweep.sbatch`.
- **Result (selected pairs / cliques; Spearman of coaccess on shared pairs):**

  | k | cap | seed | pairs | cliques | gold-FDR recovered | Spearman |
  |---|---|---|---|---|---|---|
  | 40 | 10k | 555 | 17,839 | 277 | 12.7% | 0.33 |
  | 50 | 8k | 555 | 19,839 | 379 | 13.6% | 0.33 |
  | **50** | **10k** | **555** | **20,613** | **359** | **14.3%** | **0.31** |
  | 50 | 12k | 555 | 5,332 | 66 | 5.6% | 0.29 |
  | 50 | 15k | 555 | 19,694 | 325 | 14.4% | 0.29 |
  | 50 | 10k | 2020 | 18,563 | 308 | 13.4% | 0.33 |
  | 60 | 10k | 555 | 22,671 | 497 | 15.1% | 0.30 |
  | 75 | 10k | 555 | 24,835 | 654 | 15.9% | 0.28 |

- **Outcome:** k=50 / cap 10k / seed 555 matches the gold network's SIZE best (359 vs 355
  cliques, largest module 6 vs 5) and became the "Our Run". Pair-level agreement stays low at
  every setting (Jaccard ~0.06, Spearman ~0.3): the counts can be matched, the exact pairs
  cannot, consistent with metacell sampling being intrinsically unstable. Higher k inflates
  cliques. The cap=12k point is an unexplained outlier (5k pairs); rerun before trusting it.
- **Files:** `cobinding/slurm/run_rbbp4_parameter_sweep.sbatch`; results in
  `cobinding/results/RBBP4_sweep_k*_i*_s*/compare_to_gold.txt`.

### 2026-10-07 — Codebook motifs rescue 11 previously motif-less TFs
- **Change:** AME (`--scoring avg`) of each TF's peaks/bins against `codebook_top1.meme`
  (`motif_analysis/slurm/motif_enrichment_codebook.sbatch`, array 0-10; genome/OCR backgrounds,
  peaks and bins). `scripts/fill_codebook_known_sheet.py` writes the own-motif adj. p into the
  Codebook-only rows of `TF1000cells_motifs.xlsx`.
- **Outcome:** 11 TFs moved from "unknown" to "known motif": ZNF507, MBD3, ZNF703, GLYR1,
  FLYWCH1, ZNF367, ZNF746, POGK, ZBTB40, ZNF606, ZNF503. Shrinks the set for the novel-motif
  module (Steps 4-5).
- **Commits:** `2d1d6a9`, `3ddd900`.

### 2026-10-05 → 10-09 — 10 kb Raw / Imputed / Chromnitron / Bulk Pearson per TF
- **Context:** per-TF genome-wide check of how the imputed aggregate relates to the raw
  aggregate, the Chromnitron sequence prediction (`HEK293T_SA`) and bulk ChIP.
- **Change:** `downstream/tf_hitag_pearson/build_aggregate_matrix.py` (10 kb bins, SLURM array
  `tf_aggregate_pearson.sbatch`) → `build_bin10kb_matrices.py` assembles per-TF 4×4 matrices
  plus raw-vs-imputed (all TFs) and imputed-vs-pred (TFs with a Chromnitron track; 36 lack one,
  `bin10kb/tfs_without_pred.txt`). `apply_spqn_imputed_pred.py` applies the compartment-style
  SpQN (cell-count covariate) to imputed-vs-pred, diagonal kept as the matched Pearson.
  1 kb variant in `build_bin1k_correlations.py` (plot layout enlarged). Old per-TF result
  files under `ctcf_hitag_pearson/` and `tf_hitag_pearson/` were removed from git (`8743036`).
- **Example (CTCF):** Raw–Imputed r=0.71; Pred–Bulk 0.67; Raw/Imputed vs Bulk ~0.37 and vs
  Pred ~0.30. Imputation tracks its own raw input far more than the external references.
- **Files:** `downstream/tf_hitag_pearson/*.py`, `downstream/slurm/tf_{aggregate_pearson,pearson_bin1k}.sbatch`.

### 2026-10-05 — Cicero co-binding: two-stage reproducibility filter (vs Hi-C loops)
- **Motivation:** single-round Cicero coordinated-binding pairs barely overlap the Hi-C
  Peakachu loops (`hic/scripts/compare_loops_to_cicero_pairs.py`), suggesting many pairs may
  be spurious. Test reality by **reproducibility**: re-run Cicero RESTRICTED to the peaks in
  round-1's called pairs, call pairs again, keep only pairs significant in BOTH rounds.
- **Built (opt-in, NON-destructive — round-1 outputs untouched):**
  - `scripts/extract_pairs_peaks.py` — unique peaks from a q-filtered peak_edges.tsv.
  - `export_pmat_tf_mm.R` — new `--regions` to subset the pmat to those peaks (additive; no
    effect on existing calls).
  - `scripts/intersect_pair_edges.py` — round1 ∩ round2 unordered pairs → reproducible set
    (+ round-2 coaccess/qval), prints Jaccard / % of round1.
  - `slurm/run_cicero_two_stage.sbatch` — orchestrates: extract pair-peaks → restricted mm →
    Cicero round 2 (+ genbsp null, same shuffle-Gaussian significance) → intersect → cluster.
    Writes only `work/<TF>/cicero_stage2/` + `results/<TF>/stage2/`. Optional `LOOP_CORE/MID/
    LOOSE` runs the loop-overlap compare on round1 vs reproducible to show if it improves.
- **Run:** round 1 first (`run_cicero_cobinding.sbatch`), then
  `TF=RBBP4 sbatch cobinding/slurm/run_cicero_two_stage.sbatch`.
- **Files:** `cobinding/scripts/{extract_pairs_peaks.py,intersect_pair_edges.py,export_pmat_tf_mm.R}`,
  `cobinding/slurm/run_cicero_two_stage.sbatch`.


### 2026-10-02 — Got the Codebook data (Zenodo 15667805); wired its motifs + artifact set
- Paper: Hughes/Codebook Consortium, "An expanded codebook of human TF DNA-binding
  specificity" (Nature 2026, s41586-026-10798-9); data on Zenodo 10.5281/zenodo.15667805,
  browser mex.autosome.org (same autosome.org group as HOCOMOCO v12).
- Built `scripts/fetch_codebook.sh` (Zenodo fetcher) + `scripts/ppm_to_meme.py` (.ppm/.pcm ->
  MEME). Produces: `codebook_artifacts.meme` (37 empirical artifact motifs: poly-G, Alu/repeat,
  CAC/GGAA, NFI, self-annealing -- the "use their set" from the slide, ready MEME) and
  `codebook_top1.meme` (204 curated motifs, 1 per TF) for the v12+Codebook re-annotation DB.
- Step 1 now complete (DB build; MoSBAT still the optional upgrade over tomtom-pearson).
- Step 2 upgraded: `flag_motif_artifacts.py --artifact-tomtom` flags de-novo motifs matching
  the Codebook artifact set (caught a GGAGGG self-annealing motif that name-regex missed);
  `rank_motifs.sbatch` runs TOMTOM vs both the merged DB and the artifact DB.
- CHS=1 pulls MEX.CHS.tar (1.4 GB ChIP-seq peaks) for Step 4; GHT-SELEX on zenodo 8327970.
- Files: `motif_analysis/scripts/{fetch_codebook.sh,ppm_to_meme.py,flag_motif_artifacts.py}`,
  `motif_analysis/slurm/rank_motifs.sbatch`, `motif_analysis/NOVEL_MOTIF_FINDING.md`.

### 2026-10-02 — Novel Motif Finding Step 2: contaminant artifact filter built
- `scripts/flag_motif_artifacts.py` flags de-novo motifs whose best TOMTOM match (vs
  HOCOMOCO v12 + Codebook) is an open-chromatin contaminant family (CTCF/NFY/YY1/SP-KLF/ETS;
  `--families` takes the Codebook set verbatim). Joins onto the Step-3 ranked table and adds
  a `pass` column -> shortlist = high AUROC AND pass. Optional TE/repeat check via
  `--repeat-bed`+`--instances-bed` (needs RepeatMasker, not yet available). Wired into
  `rank_motifs.sbatch` (TOMTOM candidates vs merged DB -> flag -> ranked_annotated.tsv).
  Validated on synthetic: CTCF/SP1 matches flagged out despite high AUROC; novel Codebook
  ZNF passes. User has HOCOMOCO v12 + Codebook available (for merge_meme_db.py).

### 2026-10-02 — Novel Motif Finding for unknown TFs: start module (Step 3 = perf ranking built)
- **Goal:** turn raw de-novo "unknown" motifs (from `motif_denovo_pmat.sbatch`: HOMER +
  STREME + TOMTOM for ~45 motif-less TFs) into validated, TF-assigned motifs via a 5-step
  plan. Roadmap in `motif_analysis/NOVEL_MOTIF_FINDING.md`.
- **Built — Step 3 (the centerpiece): rank motifs by PERFORMANCE, not information content.**
  `scripts/rank_motifs_by_performance.py` scores every pos/neg sequence by a motif's best
  PWM log-odds (both strands) → **AUROC + AUPRC**, and reports info content so a low-IC
  "flat" motif with high AUROC is visible. Validated on synthetic (real AUROC 1.0, flat 0.5).
  `slurm/rank_motifs.sbatch` runs it per TF: scoring set = the TF's binding BINS (independent
  of the pmat PEAKS used for discovery → held-out-ish), candidates = HOMER de-novo + STREME.
- **Built — Step 1 helper:** `scripts/merge_meme_db.py` merges MEME DBs (tag by source) to
  rebuild `cache/motifdb/merged_human_motifs.meme` as **HOCOMOCO v12 + Codebook** (replacing
  v11) for TOMTOM re-annotation. Still need: v12/Codebook download URLs; MoSBAT (affinity)
  as the upgrade over TOMTOM pearson.
- **Not yet (need external data):** Step 2 contaminant filter (CTCF/NFY/YY1/SP-KLF/ETS +
  RepeatMasker), Step 4 triple-overlap (Codebook ChIP/GHT-SELEX peaks), Step 5 orphan→TF
  assignment (chromVAR/MARA + TF expression + phyloP, 175 motif-less TFs).
- **Files:** `motif_analysis/scripts/{rank_motifs_by_performance.py,merge_meme_db.py}`,
  `motif_analysis/slurm/rank_motifs.sbatch`, `motif_analysis/NOVEL_MOTIF_FINDING.md`.

### 2026-10-02 — Found the actual Ren-lab Cicero pipeline; aligned our params (explains the score gap)
- **Source:** Zu 2023 Nature & Li 2021 Nature (Songpeng Zu / Yang Eric Li; **Kangli Wang**
  co-author = our colleague). Code: `github.com/yal054/snATACutils`,
  `bin/snapATAC.runCicero.R` (real) + `bin/snapATAC.runCicero.shuf.R` (nulls).
- **Why our coaccess didn't match his (Spearman 0.13–0.30) — parameter mismatch, not just
  intrinsic noise:**
  | param | Ren-lab | ours (was) |
  |---|---|---|
  | cells | **downsample to 1000** (seed 2020) | ALL (RBBP4 163k) |
  | `make_cicero_cds(k=)` | **10** | 50 |
  | `run_cicero` window | **500 kb** (default) | 1 Mb |
  | seed | **2020** | 555 |
  | p-value null | **`perm`=genBsp random bootstrap** (+row/col/both shuf) → Gaussian(μ,σ) → upper-tail p → BH | colshuf only |
  Confirmed by the colleague's data path `.../Cell1000/cicero/` and `RBBP4.perm.fitConns.*`.
  Corrects my earlier `n≈8500` (that assumed a correlation t-test; the real significance is
  the **shuffle Gaussian** on the genBsp null, so `n` never entered).
- **Change — align to Ren-lab:** new `cobinding/configs/cicero_renlab.yaml`
  (max_cells 1000, k_metacell 10, window_bp 500000, seed 2020); `03_run_cicero.R` gains the
  `genbsp` null (exact `genBsp`: random bootstrap, matched nnz, double `set.seed`);
  `run_cicero_cobinding.sbatch` now defaults `CFG=cicero_renlab.yaml` + `SHUFFLE_MODE=genbsp`.
- **Next:** rerun RBBP4 `IGNORE_FITCONNS=1 REBUILD_CICERO=1` on the renlab config, then
  `compare_raw_cicero_conns.R` vs his `RBBP4.conns.rds` — Spearman should rise well above
  0.13–0.30 now that cells/k/window/null match. Exact bit-match still limited by which 1000
  cells + UMAP seed, but the significance FRAMEWORK and param set now mirror his.
- **Also available in snATACutils (not yet used):** `run.predictGenePeakCorrJoint.R`
  (gene–peak correlation), `generate_ccans` (CCANs) — relevant if we extend beyond pairs.
- **Files:** `cobinding/configs/cicero_renlab.yaml`, `cobinding/cicero/scripts/03_run_cicero.R`,
  `cobinding/slurm/run_cicero_cobinding.sbatch`.

### 2026-10-02 — Cicero replication: wire the Ren-lab shuffle null into the main pipeline (exact match only from his table)
- **Question:** can we replicate the colleague's RBBP4 pairs AND p-values exactly?
- **Answer:** **Exact replication only from HIS table** (`RBBP4.perm.fitConns.res.txt`
  coaccess + `*.para.txt` meanShuf/stdShuf), not by rerunning Cicero. Already wired:
  `run_rbbp4_labconns.sbatch` + `cicero_conns_to_edges.py --pval-method {precomputed,shuffle}`
  reproduce his 17,450 `.sel` / 11,342 FDR≤0.05 / 355 cliques. Cicero itself emits no
  p-values; his **permutation (shuffle) null** does, and we matched it.
- **Why not from our own run_cicero:** same pmat gives ~96% of his candidate pairs but the
  **coaccess ranking disagrees (Spearman ~0.13–0.30)**. Cicero coaccess is set by the
  **metacell aggregation** (LSI→UMAP embedding + kNN sampling in `make_cicero_cds`), which is
  not reproducible without his exact embedding/seed — likely intrinsic (two seeds of our own
  run would also disagree). So a p-value filter on *our* Cicero will not return his `.sel`.
  Diagnostic to confirm intrinsic-ness: run our Cicero twice with different seeds, Spearman
  the coaccess (`compare_raw_cicero_conns.R`).
- **What we CAN do for all TFs (not just RBBP4):** apply his significance **methodology** to
  our own Cicero. The infra existed (`03_run_cicero.R` shuffle modes colshuf/rowshuf/perm →
  Gaussian `shuffle.para.txt`; patched `make_cicero_cds` cap → ~8.5k metacells) but the main
  per-TF pipeline defaulted to the t-test. **Change:** `03_run_cicero.R` now takes `--shuffle`
  (non-'none' writes to `cicero_shuf/`); `run_cicero_cobinding.sbatch` runs the real + shuffle
  Cicero and sets `SIG_METHOD=shuffle` (colshuf null → Gaussian p → BH, filter FDR≤0.05) by
  default, so every TF gets Ren-lab-style significance. `SIG_METHOD=ttest` keeps the old path.
- **Bottom line:** his EXACT RBBP4 numbers → from his table; his METHOD (shuffle null + BH) →
  now applied to our Cicero for all TFs. Bit-matching his per-pair scores is out of reach.
- **Files:** `cobinding/cicero/scripts/03_run_cicero.R`,
  `cobinding/slurm/run_cicero_cobinding.sbatch` (+ existing `run_rbbp4_labconns.sbatch`,
  `cicero_conns_to_edges.py`, `compare_raw_cicero_conns.R`).

### 2026-09-24 — Enrichment-ratio RESULT: real complexes separated; several earlier "hits" were activity artifacts
- **Ran** `CORR_TRANSFORM=enrichment` (domain units, results_compartment_enrichment_domain_sm2).
  Baseline collapsed: off-diag **median +0.85 → −0.02** (min −0.66, p95 +0.32); confound
  `corr(log10 cells, mean_corr)` = +0.13. Heatmap = ~0 (blue) background with discrete red
  co-occupancy blocks — a real discriminator vs the old all-red activity matrix.
- **CONFIRMED complexes (score = mean pairwise enrichment-r above ~0 background):**
  - PRC2 `EZH2/MTF2` = **+0.67** (cleanest, strongest) ⭐
  - boundary `MAZ/ZNF143` = **+0.35** (and `+CTCF` = −0.10 → CTCF-independent) ⭐
  - cohesin `CTCF/STAG2` = **+0.28**
  - NuRD `RBBP4/RBBP7/MBD3` = **+0.26** — **rescued** (the activity baseline had masked it)
- **CORRECTION — earlier percentile-based "hits" were shared-territory/activity artifacts,
  they COLLAPSE under enrichment:** `WIZ/ZNF644` (G9a) +0.03, `FOXK1/MLX` +0.04,
  `DR1/POGK/ZNF746` +0.07, repressive super-module +0.07. **Do NOT motif-confirm these as
  complexes** — supersedes the 2026-09-23 shortlist.
- **Dominant emergent module (caveat):** a large `RBBP4/XPA/E2F3/DDIT3/RBBP7/CTCF/SAFB/ZNF703`
  clique (mean +0.65; RBBP4-XPA +0.91, E2F3-RBBP4 +0.88) — an RbAp48/DREAM/architecture hub.
  BUT these are the **highest-cell TFs**, and the confound is +0.13 (nonzero), so this may
  carry **residual complexity bias**. Rule it out before claiming: rerun
  `CORR_TRANSFORM=enrichment SPQN=1` (enrichment kills the activity baseline, SpQN the
  residual cell-count effect) and/or check at peak scale.
- **New candidate modules to look at:** `HOXB9/NME2` (+0.69), `MBD3/NME2/HOXB9/DR1` (+0.54),
  `CHAMP1/ZBTB43/ZBTB7A` (+0.42).
- **NEXT (cluster agent):** motif-confirm the CONFIRMED list (PRC2, MAZ/ZNF143, cohesin,
  NuRD) — not the collapsed ones; then re-score after `enrichment + SpQN` to settle the
  high-cell RBBP4/XPA/E2F3 hub. Data: `tf_similarity_genome.tsv` in the results dir.
- **Files/inputs:** `results_compartment_enrichment_domain_sm2/tf_similarity_{genome,A,B}.tsv`.

### 2026-09-24 — Compartment matrix is activity-dominated, not cell-count-confounded; add enrichment-ratio transform
- **Context:** The raw compartment TF×TF matrix (RPKM, colored by raw Pearson r,
  vmin 0.80) shows a solid all-red top block that *looked* like the complexity confound.
- **Finding — it is NOT the cell-count confound.** `corr(cells, mean_corr) ≈ 0` and the
  red block is **depth-mixed** (RBBP4 181k cells sits with SETDB1/ZNF503/ZNF606 ~1k, all
  ~0.97). The slab is the **A/B compartment-activity baseline**: every TF puts more reads
  in active A domains → all TFs correlate ~0.9 via that shared shape. Compartment-scale
  aggregation makes even 1k-cell TFs well-measured, so depth doesn't drive the correlations
  here. The "cleaner" percentile-colored plots differ from the raw-r plot **only by coloring**
  (rank-spread hides the high baseline), not by real de-confounding.
- **Correction to the entry below:** the "SpQN removed the confound (→0)" reading measured
  the file `compartment_counts_genome.tsv`, which is the **RAW** matrix (already `corr≈0`).
  SpQN did **not** do the de-confounding at compartment scale — it's ~a no-op there because
  there was little cell-count bias to begin with. SpQN's real value is at **peak scale**
  (the original `tf_complexes` all-red rich-club), where features are sparse/noisy.
  RPKM/per_cell (per-TF) and SpQN (cell-count) all leave the activity baseline untouched.
- **Change:** added a per-domain **enrichment ratio** (observed/expected): each domain ÷ its
  across-TF mean, subtracting the shared activity baseline so each TF's *deviation* (where
  complexes live) drives Pearson. It is a per-DOMAIN op → it actually changes the correlation
  (unlike the per-TF no-ops). `compartment_rpkm_correlation.py --transform enrichment`;
  sbatch `CORR_TRANSFORM=enrichment` (build NORM stays rpkm).
- **Validation (synthetic: activity baseline + planted complex):** raw median **+0.85**,
  complex−background gap **+0.02** → enrichment median **0.00**, gap **+0.50**. Baseline
  removed, complex separates cleanly.
- **Complexes still valid:** PRC2, cohesin, WIZ+ZNF644, MAZ+ZNF143, etc. are real
  co-occupancy (visible in raw too) — just not "SpQN-revealed."
- **Next:** run `CORR_TRANSFORM=enrichment`; check whether modules tighten / new ones emerge
  above a now-zero baseline; keep SpQN for the peak-level analysis.
- **Files:** `tf_complex/scripts/compartment_rpkm_correlation.py`,
  `tf_complex/slurm/05_compartment_rpkm.sbatch`.

### 2026-09-23 — SpQN result: complexity confound removed + new candidate complexes (for motif confirmation)
> **CORRECTED 2026-09-24 (see entry above):** the matrix measured here was the RAW compartment
> matrix (already `corr(cells,mean_corr)≈0`). SpQN did **not** do the de-confounding — the
> compartment matrix is *activity*-dominated, not cell-count-confounded. The candidate
> complexes below remain valid (real co-occupancy); ignore the causal claim that SpQN
> revealed them.
- **Status:** SpQN on the A/B-compartment TF×TF correlation **removed the cell-count
  confound.** On the delivered genome-scope matrix, `corr(cells, mean_corr) = +0.00`
  (linear) / `+0.09` (vs log10 cells) ≈ 0. Concrete proof: RBBP4 (181,396 cells)
  mean-corr **0.44** vs HOXC4 (1,023 cells) **0.58** — the deepest TF is *less* sticky
  than a shallow one, so the "deep-TF rich club" is gone. (Still want the pre-SpQN
  `+X` from the `05_compartment_rpkm` `.out` `confound` line to headline the delta.)
- **Data analyzed:** `compartment_counts_genome.tsv` = the SpQN-corrected TF×TF matrix,
  **percentile-transformed** (off-diag quantiles uniform `[.05,.25,.50,.75,.95]`), 79 TFs.
  Values below are mean pairwise **percentile** of Pearson r (background median = 0.50;
  ≥0.90 = strong co-occupancy). Method: Bron–Kerbosch cliques + reciprocal-best-partner
  pairs + per-module mean-percentile scoring.

- **Validation (positive controls):**
  - PRC2 `EZH2+MTF2` = **0.98** ✓
  - Cohesin/insulator `CTCF+STAG2` = **0.93** ✓
  - NuRD core `RBBP4+RBBP7+MBD3` = **0.60** ✗ — NuRD does NOT co-occupy at compartment
    scale (expected; NuRD is peak-scale → check via the Cicero/cobinding track).

- **NEW candidate complexes/modules (ranked; to confirm by motif co-enrichment):**
  1. **G9a/GLP H3K9-methylation** — `WIZ + ZNF644` = **0.98** (mutual best partners).
     Both are documented G9a–GLP (EHMT2/EHMT1) components → strongest, literature-backed
     de-novo hit.
  2. **Repressive-chromatin super-module** — `WIZ + ZNF644 + MTF2 + SMARCA1` = **0.99**
     (H3K9 + H3K27/PRC2 + ISWI remodeling co-occupying the same territory).
  3. **CTCF-independent boundary** — `MAZ + ZNF143` = **0.98**, while `MAZ+ZNF143+CTCF`
     = **0.40** (CTCF does NOT join → matches MAZ-as-CTCF-independent-boundary reports).
  4. **Metabolic** — `FOXK1 + MLX` = **0.99** (extends to SREBF2 = 0.89). MLX↔MondoA/ChREBP,
     FOXK1 glycolysis regulator.
  5. **Basal/NC2 repressor** — `DR1 + POGK + ZNF746` = **0.98** (DR1 = NC2β).
  6. **NuRD/DREAM-adjacent pairs** — `RBBP7 + ZNF703` = 0.98 (ZNF703 recruits NuRD);
     `E2F3 + RBBP4` = 0.998 (RbAp48 in Rb–E2F/DREAM).
  - Other strong reciprocal pairs to sanity-check: `SRCAP–MLX` 0.998, `NFYA–AKAP8L` 0.984,
    `MBD3–ZNF777` 0.962, `NME2–NFYA` 0.959, `SOX4–TRAFD1` 0.996.

- **Caveats (state in any writeup):** compartment-scale co-occupancy = shared large-scale
  territory, **not** proof of physical interaction; some high pairs are shared-territory
  coincidence (e.g. `RBBP4–XPA` 1.00). The **A/B-activity confound** still shapes the big
  blocks — trust the *within-block tight pairs above*, not the blocks. SpQN can over-flatten
  at n=78; validation complexes surviving is the reassurance.

- **NEXT (cluster agent):** confirm the ranked modules by **motif co-enrichment** — do the
  paired TFs' motifs co-occur in the same regions above background? Prioritize the two clean
  literature-backed hits **WIZ+ZNF644 (G9a/GLP)** and **MAZ+ZNF143 (CTCF-independent
  boundary)**. Cross-check all strong pairs against CORUM/BioGRID (annotated vs novel), and
  against the peak-level Cicero/cobinding results (esp. NuRD, which should appear there but
  not here). Motif pipeline: `motif_analysis/slurm/motif_enrichment.sbatch` (AME `--scoring avg`).
- **Files/inputs:** `compartment_counts_genome.tsv`, `data/TF1000cells.meta.csv`,
  `tf_complex/scripts/compartment_rpkm_correlation.py` (`--spqn`).

### 2026-09-23 — Compartment correlation: cell-count normalization is a no-op; wired SpQN (with caveat)
- **Context:** The A/B-compartment TF×TF correlation has a complexity bias — TFs
  with more cells correlate with each other. PI suggested normalizing by cell count.
- **Finding:** Dividing each TF by its cell count is a **per-TF scalar → Pearson
  scale-invariant → no-op** (the new `per_cell` transform gives a byte-identical
  matrix to RPKM; same as CPM). The bias is not magnitude but **differential
  measurement noise**: low-cell TFs have noisy profiles → attenuated correlations;
  high-cell TFs are clean → correlate strongly with each other. Scaling can't touch
  signal-to-noise. Real fixes: equalize cells by **downsampling**, or **SpQN**.
- **Change:** Wired **SpQN** (Wang/Hicks/Hansen 2022) into
  `compartment_rpkm_correlation.py` (`--spqn`, reuses the vetted `tf_complexes.spqn`,
  covariate = per-TF cell count) + `_confound` diagnostic (`corr(cells, mean_corr)`
  before/after) + `SPQN=1` sbatch knob. Writes `spqn_similarity_<scope>.tsv`;
  clusters/plots the corrected matrix.
- **Caveat (validated on synthetic):** at ~78 TFs SpQN is coarse and its
  level-to-reference mechanism raised the off-diag median (+0.65→+0.85) while only
  partly cutting the confound (+0.66→+0.48) and **flattening a planted complex**
  (gap 0.18→0.04). So it may make the matrix uniformly red and wash out NuRD/PRC2
  rather than surface them. **Judge on real data via the diagnostic + whether
  NuRD (rbbp4/rbbp7/mbd3) and PRC2 (ezh2/mtf2) stand above background;** if not,
  fall back to downsample-to-equal-cells. Separate confound (all TFs prefer active
  compartments) still needs a per-domain enrichment ratio.
- **Files:** `tf_complex/scripts/compartment_rpkm_correlation.py`,
  `tf_complex/slurm/05_compartment_rpkm.sbatch`.

### 2026-09-23 — Cicero co-binding: run on the fragment-called peak matrix (the real fix)
- **Context:** After adding significance (below), a validation run still barely
  matched the lab gold — pair Jaccard 0.028, ~7k regions/5k edges vs gold ~20k/17k.
  Significance was **orthogonal**; the real problem was the **input peak universe**.
- **Diagnosis chain:**
  - Our cobinding Cicero was fed peaks from `call_raw_peaks.py`, which calls MACS on
    the **1 kb-bin** pseudobulk (synthetic fragments at bin midpoints). That quantizes
    peaks to a 1 kb grid → **0 exact coordinate matches** with the lab's fragment
    peaks, and ~⅓ as many sites.
  - The lab's gold peaks are variable-width fragment MACS peaks (min 150, median 262).
    Resolution itself is *not* the blocker: gold peaks collapse onto 1 kb bins nearly
    losslessly (19,199 bins, 0.6% pairs lost) — so a bin-level analysis *could*
    recover ~99%; the gap was sensitivity/wrong sites, not the 1 kb grid.
  - We do **not** have raw fragments. But the colleague sent a **fragment-called peak
    matrix**, `data/TF1000cells.pmat.mtx.rds` (237,450 peaks × 885,203 cells, all TFs
    pooled, mean width 412 bp) — the correct universe we'd been ignoring.
- **Change:** New `cobinding/scripts/export_pmat_tf_mm.R` subsets the pmat to a TF's
  cells (barcodes from `unified/work/<tf>/mm/barcodes.tsv.gz`), filters
  `min-cells-per-peak`, and writes the `mm/{matrix,regions,barcodes}` trio that
  `02_build_cds.R` consumes. `run_cicero_cobinding.sbatch` now calls it instead of
  `export_tf_cicero_mm.py` (1 kb-bin path); added `PMAT`, `MIN_CELLS_PER_PEAK`,
  `MIN_PEAKS_PER_CELL`, and `IGNORE_FITCONNS=1` (force the pmat path on RBBP4 to
  compare vs gold). Validated the exporter end-to-end locally (valid mm, 100% barcode
  match, filters applied).
- **Open items / caveats:**
  - **pmat vs gold peak universe barely overlaps** (0 exact, 12% ≥1 bp, 7.8%
    center-in) — likely a **genome-build mismatch** (fitConns hg19 vs pmat hg38?) or
    the fitConns used a *separate* RBBP4-specific peak set. So a pmat run won't
    bit-for-bit reproduce fitConns; validate by network quality/significance, or get
    the colleague's exact inputs. **Next: liftOver test to settle the build question.**
  - Barcode-format match between `unified` mm and the pmat is asserted at runtime
    (fails loud) but unverified until a cluster run.
  - Cell-count parity unresolved: RBBP4 = 181,396 pmat cells vs a *back-calculated*
    (assumption-laden, possibly wrong) lab n≈8.5k. Not treating 8.5k as fact.
  - Non-fitConns path still keeps all edges at cluster time (`CLUSTER_QVAL=1`); wiring
    the new FDR into that filter is a deliberate follow-up.
- **Files:** `cobinding/scripts/export_pmat_tf_mm.R` (new),
  `cobinding/slurm/run_cicero_cobinding.sbatch`.

### 2026-09-23 — Cicero co-binding: add the missing significance (fitConns pval/qval)
- **Context:** Our co-binding cliques looked far less significant than the lab
  colleague's `fitConns` workbook. Root cause found in our own code: Cicero's
  `run_cicero()` emits **only** a `coaccess` score (regularized partial
  correlation, [-1,1]) — **no p-value / FDR**. `cicero_conns_to_edges.py`
  hardcoded `qval=0`, so downstream `q<=0.05` clique filtering was meaningless on
  any TF we ran ourselves. We only matched the reference on RBBP4 because we
  *inherited* the colleague's q-values from their fitConns file. The genuine
  Ren-lab Cicero papers (mouse cerebrum *Nature* 2021; human brain *Science* 2023)
  also just threshold the coaccess score — the per-pair significance is an add-on.
- **Diagnosis:** Reverse-engineered the fitConns `pval` from the reference RBBP4
  data — it's a **correlation-significance test on the coaccess score** (t-test /
  Fisher-z) with effective n ≈ number of cells/metacells (calibrated n≈8,531 for
  RBBP4, ~10k cells), then BH-adjusted. It's a smooth function of `coaccess`
  alone → rules out any permutation or distance-decay null.
- **Change:** `03_run_cicero.R` now records `n_metacell` in `cicero_info.tsv`;
  `cicero_conns_to_edges.py` computes a two-sided t-test (`df=n_eff-2`) on each
  pair's coaccess + BH `qval` (new `--effective-n`, default `metacell`, read from
  the sibling info file). `cluster_peaks.py` now filters on real FDR. Kept it in
  the co-binding path only — the Cicero **imputation** path is retired, untouched.
- **Outcome / caveat:** Model is exact at the q≈0.05 cutoff and the 2.22e-16 floor,
  within ~1 order of magnitude in the mid-range (reference likely uses a per-pair
  n we don't get from `run_cicero`'s output). Good enough for a first pass; refine
  to per-pair n if needed. **To try:** run our own Cicero on a TF (generates
  `n_metacell`), check the `significance: n_eff=… FDR<=0.05: X/Y` log line.
- **Files:** `Cicero/scripts/03_run_cicero.R`,
  `cobinding/scripts/cicero_conns_to_edges.py`.

### 2026-09-13 — Start of this research journal
- **Context:** Project has grown across many pipelines and several subtle,
  hard-won methods decisions; needed a single reviewable record of major updates.
- **Change:** Created `RESEARCH_JOURNAL.md` at the repo root, back-filled with the
  full history below.
- **Outcome:** Going forward, every major update gets an entry here.

### 2026-09-09 → 09-13 — ChromHMM-18 RPKM correlation: "all-red" was a color-scale artifact
- **Context:** Replicating the reference "TF chromHMM18 rpkm ratio pearson cor"
  figure. First cluster run looked degenerate — a near-uniform red heatmap
  (median off-diagonal Pearson r ≈ 0.96; `r(CTCF,RBBP4)=1.000`).
- **Investigation:** Detoured through "needs an across-TF ratio / log / Spearman"
  (all wrong for this data). The real issue: the meaningful structure lives in the
  0.65–0.90 band, and the original plot auto-scaled `vmin`≈0.68 **and** crammed in
  a 4th panel, saturating everything ≥0.85 to red.
- **Change:** Plain **RPKM → Pearson** is the correct and sufficient pipeline.
  Fixed the plot to the reference's scale (`vmin=0.65, vmax=1.0`, RdYlBu_r) and
  clean layout (dendrogram | heatmap | cell-count bars). With that, the real data
  reproduces the reference's two-block structure — CTCF/STAG2/E2F3/NEUROD4/RBBP4
  vs. MEF2A/THAP6/ZNF143 — faithfully.
- **Outcome:** RPKM normalizes state length + per-TF depth at once; no second
  normalization needed. Lesson: verify the *visualization* before re-deriving the
  method. Also applied the validated ChromHMM RPKM workflow to A/B compartments,
  and recorded why RPKM cannot rescue per-domain compartment correlation.
- **Files:** `tf_complex/scripts/{build_chromhmm_matrix,chromhmm_correlation}.py`,
  `tf_complex/slurm/04_chromhmm_rpkm.sbatch`. **Data:** ENCODE `ENCFF071AXS`
  (HEK293T ChromHMM-18, hg38). **Commits:** `5e8e3f0`, `0685fda`, `45356fa`,
  `afe584d`, `9f8ec27`.

### 2026-09-04 → 09-10 — Motif enrichment: scoring, backgrounds, and the accessibility wash
- **Context:** Can imputed data recover TF-specific motifs, and does an
  open-chromatin-region (OCR) background beat a whole-genome background?
- **Findings / changes:**
  - **AME `--scoring max` vs `avg`.** `max` maximized raw sensitivity but wrecked
    specificity (NRF1's own motif fell from rank 1 → rank 79) and produced
    meaningless 1e-100…1e-4000 p-values (AME's Fisher/rank-sum scales ~exponentially
    with sequence count). Reverted default to **`avg`**, which ranks the target
    motif at the top. The metric that matters is **target-motif rank**, not the
    absolute p-value. (Initial `avg→max` change was commit `7180509`; reverted
    `b220cf0`.)
  - **HOMER OCR background works correctly.** Against "open chromatin minus the
    TF's own peaks," the imputed TF motif comes out P≈1.0 — *real depletion*, not a
    bug: e.g. CTCF motif in only 2.3% of imputed target peaks vs 9.8% of the OCR
    background (real CTCF ChIP is >70%). The imputed peaks land in generic
    accessible regions and miss true sites, which stay in the background. Added
    `-cpg -olen 3` (HOMER practicalTips) to kill poly-G/Maz junk (`b365709`).
  - **Accessibility wash (core biological conclusion).** Imputed q<0.05 peaks are
    largely TF-nonspecific (75–91% shared across TFs) → generic GC motifs; a
    matched OCR background does **not** rescue TF specificity. Honest table:
    Raw recovers the motif; Imputed/genome-bg still recovers it (easy contrast);
    Imputed/OCR-bg fails for both AME(avg) and HOMER → imputation adds
    accessibility, not TF specificity.
  - Consensus subtraction (`TF_SPECIFIC=1`) partially recovers some motifs
    (NRF1 q≈0.025, HOXD10, FOXK1, HOXA5).
- **Files:** `motif_analysis/slurm/motif_enrichment.sbatch`,
  `motif_analysis/summarize_motif_table.py`, `motif_analysis/scripts/emit_bins_bed.py`.
- **Memory:** `imputed-peaks-accessibility-wash.md`.

### 2026-09-04 — TF co-occupancy correlation confound (CPM / fraction is a Pearson no-op)
- **Context:** TF×TF co-occupancy matrix came out as an all-red "rich club";
  attempts to normalize by CPM / per-TF fraction didn't help.
- **Change / outcome:** Proved **per-TF (per-column) scaling — CPM, fraction — is a
  mathematical no-op for Pearson** (scale invariance; max|ΔR|≈2e-16). The confound
  is *structural* (peak-count / domain-size / domain-activity driven), not
  magnitude. Fixes that actually work: correlate over uniform units and normalize
  by both length and depth (→ this fed the ChromHMM-RPKM approach). Removed the
  broken `pca` metric (row-centering made sparse TFs collinear → spurious 36-TF
  block); defaulted to Pearson/Jaccard.
- **Commits:** `4b66def` (PCA bug), `fd811d6`, `8604de8` (CPM), `614afe6`
  (domain size), `b95e027` (fraction), `9970586` (bin width).
- **Memory:** `tf-complex-parallel-analysis.md`.

### 2026-08-26 → 09-01 — A/B compartments + Hi-C, and A-A/B-B co-binding
- **Context:** Stratify TF co-occupancy by A/B compartment to find complexes.
- **Change:** Built the Hi-C pipeline for A/B compartments (matched HEK293T Hi-C,
  SRR24709565, MboI, GSE233166 → hg38 via runHiC → cooltools), set resolution to
  **25 kb**, and added A-A and B-B correlations plus per-compartment motif analysis.
  Reformatted all correlation matrices to the "complexity" layout (heatmap +
  per-TF cell-count bar).
- **Commits:** `c4620a7`, `5459580`, `0d40691`, `ad4e496`, `5c2cba9`, `a7156fb`.
- **Memory:** `hic-compartments-cobinding.md`.

### 2026-08-26 → 09-09 — Co-binding higher-order clusters (Cicero) module
- **Context:** Discover higher-order co-binding regions beyond pairwise.
- **Change:** `cobinding/` module — per-TF Cicero peak co-accessibility → region
  graph → higher-order clusters/cliques (nodes are **peaks**, not TFs). Added
  single force-directed canvas, dropped isolated pairs, and annotated cliques with
  ChromHMM state, A/B compartment, and central genes (30.7% of distal partners sit
  in promoter chromatin).
- **Commits:** `c51d719`, `f8e9ea1`, `c6d9ada`, `46a63e6`, `b3ab734`, `db988eb`,
  `dcf5465`.
- **Memory:** `cobinding-higher-order-clusters.md`.

### 2026-08-19 → 08-25 — Motif Enrichment Analysis (MEA) pipeline introduced
- **Context:** First motif-enrichment capability on the imputed calls.
- **Change:** Added MEA scripts (HOMER known/de-novo + MEME-suite AME over
  HOCOMOCO v11 full), fixed region-shortage and background bugs, wired the
  genome-vs-OCR background comparison, and standardized peaks at MACS3 q<0.05.
- **Commits:** `1ca2f2b`, `acd8b4f`, `8899ec6`, `df9e7be`, `d51dceb`, `e48a65f`.

### 2026-08-17 — Downstream redesign: pos/neg universe, OCR filtering, peak-call standard
- **Context:** Earlier universes/peak definitions were inconsistent across TFs.
- **Change:** Redefined positive/negative universes, added Open-Chromatin-Region
  filtering, and set the project peak-calling standard. Corrected CTCF's positive
  peak set (an inflated ~322k-peak set from the wrong BED → ENCODE `ENCFF314ZAL`,
  HEK293 CTCF ChIP) and the CTCF negative-bin definition (not-CTCF-bound cCRE
  universe + zero-bulk-read filter). Committed configs for all 1000-TF imputations.
- **Commits:** `8f61059`, `dfad51a`, `a3b3770`, `d8d0ffa`, `9a2b847`.
- **Memory:** `ctcf-positive-peakset-fix.md`, `ctcf-negative-bin-definition.md`.

### 2026-07 → 2026-08-17 — Multi-TF downstream expansion + open-chromatin masking
- **Context:** Scale downstream from a few TFs to the panel; make imputed-only
  calls outside accessible chromatin less credible.
- **Change (detailed in `CHANGES_July_to_August_2026.md`):** `all_universe` eval
  mode and bulk×bulk reference matrices; HEK293T OmniATAC open-chromatin mask
  (GSE302716 via ENCODE ATAC pipeline v2.2.3; IDR-optimal ~72,182 peaks →
  ~57,286/3.03M bins "open"); post-mask peak recall and refreshed slides; large
  disk cleanup (~187 GB → ~11 GB) and `.gitignore` overhaul.
- **Note:** Most of this period was **not** committed (git quiet 07-01 → 08-17);
  that markdown is the durable record.

### 2026-06-04 → 06-29 — Unified imputer + peak-calling standardization; TF panel growth
- **Context:** Consolidate multiple imputation methods into one model and settle a
  reproducible peak-calling scheme.
- **Change:** Added the **unified** model; migrated MACS2 → **MACS3**; swept
  peak-calling q-value / span / per-bin quantile and coverage-spread parameters;
  tightened negative-background definition; added data-preparation pipelines and
  configs for new TFs with bulk data.
- **Commits:** `88b0e99`, `be1fc07`, `b558aed`, `641427a`, `e807…`(data-prep),
  `d4ab8f6`.

### 2026-05 — Imputation method bake-off
- **Context:** Find the best imputer for sparse per-TF binding.
- **Change:** Implemented and compared **cisTopic, FITS, scOpen, MAGIC, PUscOpen,
  scBasset, Borzoi**, plus **combined** pipelines (scBasset×cisTopic,
  scBasset×PUscOpen, scBasset_cisTopic_PUscOpen). Added Sens/Spec/F1 and
  held-out-reconstruction evals, bulk-comparison metrics, Cicero, and bigwig
  export. Repeatedly fixed data-leakage in the PU (positive-unlabeled) masking.
- **Commits:** many; e.g. `f28974e` (cisTopic), `911600a` (FITS), `db81a66`
  (scOpen), `102da25` (MAGIC), `a2e9757` (PUscOpen), `5d23e57` (scBasset),
  `7cc3a68` (Borzoi), `0d46f1f`/`fe7318d`/`224c91f` (leakage fixes).

### 2026-04-17 → 04-25 — Project bootstrap
- **Context:** Stand up the repo and the first imputation pipeline.
- **Change:** Initial import of the Paired-Tag pipeline, references, and conda env;
  renamed scope to **XuLab-Computations**; first cisTopic TF-imputation pipeline
  with data loaders, sparsity-tuned configs, and a held-out reconstruction eval.
- **Commits:** `b37d1a3`, `a5e2697`, `f28974e`, `86d7674`.

---

## Standing lessons (quick reference)
- **Cluster sync:** unchanged output usually = stale checkout on Longleaf; pull first.
- **Pearson scale-invariance:** per-TF CPM/fraction can't de-confound a Pearson
  correlation; fix the *units* (length + depth), not the magnitude.
- **Imputation = accessibility, not specificity:** imputed q<0.05 peaks are 75–91%
  shared across TFs; motif specificity survives only vs. easy backgrounds.
- **Motif ranking > motif p-value:** at large N every real motif is "1e-huge"; use
  the target's rank and its gap over the generic-GC pack.
- **Check the plot before the method:** the ChromHMM "all-red" scare was a `vmin`
  color-scale artifact, not a broken computation.
