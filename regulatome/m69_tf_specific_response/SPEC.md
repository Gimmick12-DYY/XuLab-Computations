# m69: TF-specific response test (side check)

Question: do Stage 1 links say which TF regulates a gene, once each gene's general responsiveness is taken out?
Side check only. The Perturb-seq benchmark stays |z| >= 2 (m23 z, top-25 % cells; 63 TFs x 11,228 genes, 707,239 testable pairs, 63,954 targets). Nothing here changes Stage 1, Stage 2 or the benchmark.

Data: m57 prefix (CUR = Stage 1 links, q <= 0.05 peaks, promoter + ABC + 10 kb, 183,470; Z; OK; PROM, DIS, DMIN, WIN, S_cur); control-cell z draws m67 out/noise_z.npz z_full (10 draws); bulk ChIP files and link rule as m66 g; m64 out/pred_*.npz (z2 label) and features.npz.

## Blocks
A. Within gene (main). Genes linked to >= 1 testable TF and not to all. Pooled share of linked pairs that are targets vs share of unlinked pairs of the same genes. Cochran-Mantel-Haenszel odds ratio stratified by gene; 95 % CI by gene bootstrap (1,000, seed 20261211). Mean |z| of linked minus unlinked TFs within gene, averaged over genes (gene bootstrap CI). Also the same with |z| converted to its percentile within the TF (removes each knockdown's overall strength). At |z| >= 2 and >= 3.
B. Link lists moved between TFs.
  B1 derangement: each TF receives another TF's whole linked-gene list (1,000 random derangements, seed 20261211). Keeps each gene's targets and each list's size.
  B2 margin-kept swap (added to the brief): curveball randomisation of the 63 x 11,228 link matrix, keeping every TF's list size AND every gene's number of linked TFs (burn-in 20,000 trades, then 1,000 samples 300 trades apart, seed 20261211). This also removes the TF-level confound (big lists on TFs with many targets). The CMH odds ratio and mean |z| difference of A are recomputed on each B2 sample.
  Reported: observed in-both, null mean, observed / null mean, null 2.5-97.5 %, one-sided empirical p = (1 + #null >= observed) / 1,001.
C. Residual label: r = (z - gene median of z over the 63 knockdowns) / (1.4826 x gene MAD over knockdowns). Targets |r| >= 2, and the top 63,954 pairs by |r|. Stage 1 in both / precision / recall / base rate / precision / base rate. Noise row: the same r computed inside each of the 10 control-cell z draws (63 pseudo-knockdowns), mean and range over draws.
D. Breakdown of B1 (and A for link subsets): per TF precision of own list on own targets / mean precision of the other 62 lists on the same targets (TFs above 1, top and bottom five); link type (own promoter; distal ABC < 10 kb, 10-50 kb, > 50 kb, no promoter summit; 10 kb window only); peak strength (top 100 / 500 / 2,000 linked genes per TF by S_cur); all TFs without the 10 broad TFs (RBBP4, XPA, RBBP7, NFYA, E2F3, ZNF507, DDIT3, SOX4, NME2, ZNF703; those in the 63).
E. Bulk ChIP reference (m66 g files, HEK293T / HEK293, full files, same link rule): A and B1/B2 among the TFs with ChIP, side by side with our links for the same TFs.
F. Gene-level model check (m64, z2 label, all-pairs frame): Spearman correlation of the gene scores between pairs of TFs (dev cross-validated predictions and the existing test predictions; median, range). Precision / recall on the C residual labels at the dev Stage 1 list size (top 122,029 pooled dev pairs) for ABC only, ABC + RNA + external, RNA + external (LightGBM and elastic net), beside the dev Stage 1 list. Dev only: the 20 test TFs are NOT scored on the residual label.

## Readings, declared before any number
Primary test: B2 at |z| >= 2.
- "TF-specific signal": B2 p < 0.01 AND the CMH OR 95 % CI lower bound > 1.
- "No TF-specific signal": B2 p >= 0.05 (observed in-both inside the null) - regardless of B1 or the pooled shares.
- Otherwise "weak / inconclusive".
- Effect size is observed / B2 null mean; below 1.05 is called "small", 1.05-1.20 "modest", above 1.20 "clear".
- If B1 shows signal and B2 does not, the B1 excess is the TF-level confound, not gene-level TF specificity.
C: Stage 1 carries TF-specific information on the residual label if its precision / base rate exceeds that of every one of the 10 noise draws.
E: bulk ChIP clearly above its null while our links for the same TFs are not -> our binding is the limit; both near 1 -> the benchmark cannot show direct binding-to-response at this depth.
F: median between-TF Spearman >= 0.9 -> the model scores are essentially gene-level. On the residual label, a precision within 1.05x of the base rate -> the model carries no TF-specific information.

Output: out/tf_specific_response.xlsx (one sheet per block + README), copied to the Mac stage1_q_cutoff folder.
