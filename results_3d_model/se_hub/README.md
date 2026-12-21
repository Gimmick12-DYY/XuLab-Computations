# Super-enhancer TF hub: chr19p13.3 (SE_0027)

Run on Longleaf on 2026-10-31 in `results_3d_model/se_hub/` (also copied here). Jobs: simulation array 7446857 (10 × 20 trajectories) and analysis plus Hi-C test 7446858.

## Step 1: super-enhancers and candidates (`scripts/01_se_candidates.py`, `02_se_hubs.py`)
**Super-enhancer calls**
- There is no HEK293 or HEK293T sample in dbSUPER, and SEdb per-sample files could not be fetched directly.
- So I called SEs ROSE-style from ENCODE HEK293 H3K27ac replicated peaks (ENCSR000FCH, ENCFF451UZW, GRCh38):
  - peaks lying entirely within TSS ±2.5 kb were excluded;
  - the remaining peaks were stitched within 12.5 kb;
  - each stitched region was scored by Σ(signalValue × width), a peak-signal proxy, because no read density was used;
  - SEs are the regions above the ROSE inflection point.
- Result: 342 SEs, median 15 kb (`step1/HEK293_SE_rose_hg38.tsv`). Each SE is annotated with its ChromHMM enhancer fraction, union ATAC overlap, and the number of TFs with a summit inside it.

**Candidate hubs**
- Candidates come from the loop-supported anchor hubs (`cobinding/results/ourrun_k50_anchor_hubs_loop_edges`). A candidate is a hub whose core or partner lies in an SE at a distal position (no TSS within 2.5 kb) and links to promoters.
- Excluded genes: SERPINH1, DNAJB1, BRD4, RPS3.
- Results are in `step1/se_hub_candidates_anchorhubs.tsv`.

| rank | SE | hub core / linked genes | SE loop-edges | TFs in SE | note |
|---|---|---|---|---|---|
| 1 | SE_0027, chr19:1,203,658–1,267,059 (63 kb, SE rank 27) | distal core chr19:1,254,122 (16 TFs) → PTBP1, TMEM259, ABCA7, POLR2E, WDR18, RPS15, C19orf25, ADAT3/SCAMP4, EFNA2 … | 12 (2 shared by ≥ 2 TFs) | 47 | **chosen** |
| 2 | SE_0211, chr19:49.49–49.51 Mb | core labelled RPS11 → PRMT1, SNRNP70, MED25, AKT1S1, PNKP … | 5 | 40 | RPS11 is ribosomal (artifact risk) |
| 3 | SE_0289, chr14:102.08 Mb (WDR20 intron) | 3 cores (12–16 TFs) → PPP2R5C promoter (322 kb, 3 TFs) | 1 long-range | 47 | strongest TF core, but only one petal |

The chr7 ACTB/FSCN1 candidate was set aside because its "SE" core lies in the ACTB gene body (a highly expressed gene).

## Step 2: Hi-C-first model (`03_prep_model.py`, `02_simulate_hicfirst.py`, `04_analyze.py`)
- **Window and chain:** chr19:430,000–2,250,000, 910 beads of 2 kb.
- **Hi-C pixel springs:** 10 kb pixels with O/E ≥ 2 become springs (1,261 restrained; 327 held out).
- **Loops:** 98 Peakachu 0.7 loops (p 0.2–0.8).
- **Hub edges:** the 12 SE loop-edges, always on.
- **No TF term;** 10,000 structures.

| metric | value |
|---|---|
| Spearman O/E vs Hi-C, held-out pixels | 0.07 (n = 327) |
| Spearman O/E vs Hi-C, unrestrained pixels | 0.02 |
| Spearman O/E vs Hi-C, restrained pixels | 0.13 |
| Loop-edges closed (< 2σ) per structure | mean 4.1 of 12; per edge 9–60% |
| Shown structure | #9259, closes 10 of 12 (top 0.2%) |

The fit to Hi-C is much weaker than for chr16 (held-out 0.23, unrestrained 0.36).

## Direct Hi-C test (`05_hic_test.py`; chr19-wide nulls, 1,000 draws)

| test | 10 kb | 5 kb |
|---|---|---|
| 12 SE loop-edges vs distance- and TF-matched pairs | 1.76×, p = 0.004 | 3.65×, p = 0.001 |
| the 2 edges shared by ≥ 2 TFs | 3.52×, p = 0.001 | 5.34×, p = 0.001 |
| SE + 12 linked elements, all pairs vs TF-matched sets | 1.08×, p = 0.27 | 1.09×, p = 0.32 |
| non-edge pairs only | 0.92×, p = 0.70 | 0.83×, p = 0.80 |
| APA, loop-edges | centre O/E 2.02 vs 0.98 control | |

The loop-edges were selected because they sit on Peakachu loops, so their own enrichment is partly circular.

## Interpretation
- **Pairwise loops, not a rosette:** the SE contacts each of its linked promoters more than matched pairs do, but the linked promoters do not contact each other. Hi-C therefore supports a star of pairwise SE–promoter loops, not a single multi-way rosette.
- **Illustrative 3D only:** the 3D structure is a rare, selected example, and the model fits this subtelomeric, gene-dense window poorly.

## Figure (`figure/`)
- `se_schematic.*`: SE-centred flower. Each petal is the chromatin between the SE and a linked element; solid = closed in #9259.
- `se_3d.*`: render (red lines = the 12 loop-edges) plus a Hi-C vs model O/E inset.
- Both use the v2 TF colours.
