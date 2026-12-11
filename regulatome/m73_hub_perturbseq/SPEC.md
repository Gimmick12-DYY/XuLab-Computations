# m73: do Figure 3 hub genes respond to the knockdown of the TFs that share the hub?

Question (PI via Yuyang, 2026-12-11): if several TFs share a coordinated binding edge (Figure 3), are the genes at that edge
changed more by knocking down those TFs than by knocking down other TFs?
Side check. Nothing in Figure 3 or the Perturb-seq benchmark changes. Written and committed before any Perturb-seq number was read.

## Prior (stated up front)
Stage 1 links show no TF-specific response (m69: swapping link lists between TFs gives observed / null 0.99, p 0.98), and about half
of the |z| >= 2 calls are at the chance level of control cells (m67). A null result here is the expected outcome and is reported as such.

## Data
- Knockdown response: m23 z (TF's top-25 % sgRNA cells vs lane-matched non-targeting cells; z = (x - control mean) / control SD),
  63 TFs x 11,228 testable genes (m57 / m69 matrix). Target = |z| >= 2 (benchmark); |z| >= 3 as sensitivity.
- Control rows: the 10 control-cell z draws of m67 (noise_z.npz z_full): non-targeting cells posing as each TF's knockdown. Every
  statistic is also computed on them; they show what chance looks like with the same genes and TFs.
- Hub genes (build_hubs.py, no Perturb-seq read): a gene belongs to a region when its TSS lies within +-1 kb of the region (Fig 3 rule).
  - Arm A (main): shared module edges > 25 kb: the same two merged regions joined inside modules of >= 2 TFs (Figure 3 panel f table,
    625 of 770 edges > 25 kb). H[t, g] = 1 when TF t is one of the TFs sharing an edge with an end at gene g's promoter.
  - Arm A2: all 770 shared edges (any distance).
  - Arm B: each TF's own modules with >= 1 edge > 25 kb (panel d module set), all regions; H[t, g] = gene g's promoter is in a module of t.
- TFs: the 63 Perturb-seq TFs that are also in the Figure 3 panel and have >= 1 hub gene in the arm. Genes: testable for all those TFs.

## Statistic
S = number of (TF, gene) hub pairs where the gene is a target of that TF's knockdown (in both). Per TF: share of its hub genes that are targets.

## Nulls (every pooled and per-TF statistic gets both)
1. TF-label swap (curveball): reshuffle which TF owns which hub gene, keeping each TF's number of hub genes (handles peak depth,
   e.g. ETS2's huge weak peak set) and each gene's number of TFs (handles genes that respond to every knockdown). 1,000 samples,
   burn-in 20,000 trades, 300 trades apart. Per-TF null = that TF's in-both count over the same samples.
2. Depth-matched genes: for each TF, its hub genes are replaced by the same number of genes matched on control expression decile x
   promoter ATAC decile (m48 strata; nearest stratum borrowed when short), 1,000 draws.
   2a pool = other hub genes of the arm (not the TF's own): the PI's comparison, depth-matched.
   2b pool = all testable genes outside the TF's hub list: are hub genes responsive at all (not TF-specific).
Empirical one-sided p = (1 + draws >= observed) / (1 + draws). Per-TF BH over TFs in the arm. Seed 20261211.

## Declared readings (main = arm A, |z| >= 2, real knockdowns)
- "Supports the idea": swap p < 0.01 AND observed / swap-null mean >= 1.10 AND pooled 2a p < 0.05 AND the observed ratio is above all
  10 control-draw ratios.
- "No TF-specific signal": swap p >= 0.05.
- Otherwise "weak / inconclusive".
- Effect size: observed / null mean < 1.05 small, 1.05-1.20 modest, > 1.20 clear.
- Per TF: a TF "passes" when BH q < 0.1 against both the swap null and 2a. The number of passing TFs is read against the same count on
  the 10 control draws (mean and max); passing TFs are only claimed if the real count exceeds the control max.
- Arms A2 and B, |z| >= 3, and leaving out the broad TFs (m45 list) or ETS2 are reported beside the main reading and do not change it.
  If A is null but B passes: the TF's own module genes respond to it, sharing the hub with other TFs adds nothing.
- 2b (hub genes vs ordinary matched genes) is descriptive only: a high value means hub genes respond to many knockdowns, which is not
  evidence that the sharing TFs regulate them.
- Power note: arm A has ~1,000 TF-gene pairs; at a ~6 % target rate the swap null expects ~60 hits, so a 10 % excess is ~6 pairs.
  Per-TF tests have a few hub genes each and are underpowered; the pooled test is the main reading.

## Worked example
RBBP4: z of RBBP4 knockdown on its arm A / arm B genes vs the matched draws; shown as a strip plot, no separate test.

## Outputs
out/hub_perturbseq.xlsx (README with the reading, Pooled, Per_TF, Control_draws, Hub_genes), plots/ (null histograms, per-TF plot,
RBBP4 strip); Mac mirror ~/Desktop/HEK293T-ATGTAG/perturbseq_matrix/hub_validation/.
