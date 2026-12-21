# TF-binding polymer model of chr16:29,730,000–31,550,000 (hg38)

This is a bridging-induced attraction model in the style of Brackley et al. 2016 (Genome Biol). It was run on Longleaf on 2026-10-28 and lives in `/work/users/d/y/dyy12/XuLab/results_3d_model/tf_polymer/`. This folder on the Mac is a copy without the trajectories.

**Inputs to the model: TF summits only.** Hi-C, Peakachu loops and Cicero edges are not inputs. They are used only for the held-out validation. There is **no loop extrusion** (no cohesin or CTCF), and the model has no other Hi-C-derived term.

## Jobs
| job | what | resources |
|---|---|---|
| 7087478 (array 0–29) | simulations: 3 strengths × 10 tasks × 20 trajectories | 1 CPU, 4 GB, ≤45 min each; 30/30 COMPLETED, longest 37 min |
| 7087479 | `03_analyze.py`, then `04_render.py` (first render) | 1 CPU, 12 GB; COMPLETED |
| 7093061, 7093964 | PyMOL re-render only (view facing the hub cores, translucent tube, no outline mode) | 1 CPU, 4 GB; COMPLETED |

Env: `/work/users/d/y/dyy12/envs/polysim` (conda-forge: OpenMM 8.1.2 on the CPU platform, cooler, scikit-learn). Rendering uses `envs/pymol3d`. The figure (`05_figure.py`) was built on the Mac.

## Model (`scripts/02_simulate.py`)
* **Chain:** 910 beads of 2 kb, σ = 1. Harmonic bonds (k = 50 kT/σ², r0 = 1), bending kb(1 + cos θ) with kb = 2 kT, and WCA repulsion between all pairs.
* **Binding beads** (`01_prep.py`): a bead is a binding bead if it holds a MACS2 summit (`TF.<TF>_peaks.q005.narrowPeak`, start + column 10) from any of the 79 TFs. That gives 495 of 910 beads.
  * Classes by TF count: 1 TF = 234 beads, 2–4 TFs = 162, ≥5 TFs = 99.
  * Attraction per class: ε_top × {0.6, 0.8, 1.0}.
* **TFs:** 200 free spheres of diameter σ, always active (no on/off switching).
  * TF–binding-bead pairs use a truncated-shifted LJ potential, cut at 1.8σ, normalised so the well depth equals the class ε.
  * All other pairs use WCA.
* **Confinement:** a harmonic spherical wall. Total volume fraction φ = 0.1 (chain + TFs), giving R = 11.15σ.
* **Dynamics:** Langevin (OpenMM LangevinMiddle, friction 1/τ, dt = 0.01τ, kT = 1). I wrote the forces directly in OpenMM rather than through polychrom, but they are the same kind of potentials.
* **Each trajectory:**
  1. self-avoiding random growth inside the sphere, then energy minimisation;
  2. 50,000 steps (500τ) of equilibration;
  3. 50 conformations, one every 1,000 steps (10τ).
* **Sampling:** 200 independent trajectories per strength, i.e. 10,000 conformations per strength.

## Strength sweep and choice
One global strength was chosen: **the best Spearman on distance-normalised O/E vs Hi-C**, which is **ε_top = 5 kT** (classes 3 / 4 / 5 kT).

| ε_top (kT) | Spearman raw | Spearman O/E | O/E ≤500 kb | TF clusters (DBSCAN 1.6σ) | TFs in the largest cluster | clusters (strict 1.25σ) |
|---|---|---|---|---|---|---|
| **5** | 0.360 | **0.111** | 0.060 | 1.9 | 88% | 12.4 |
| 6.5 | 0.358 | 0.096 | 0.059 | 1.7 | 91% | 13.7 |
| 8 | 0.415 | 0.078 | 0.054 | 2.1 | 88% | 13.9 |

The raw Spearman would favour 8 kT, but by the pre-set rule the choice is 5 kT. The comparison uses 10 kb bins, kept Hi-C bins only, and pairs at least 20 kb apart. For reference, the Hi-C-fitted PASTIS model reached a rank-normalised Spearman of 0.865, but it was fitted to the same Hi-C.

## Validation (ε_top = 5 kT, 10,000 conformations)
A contact means two beads closer than 2σ. The statistic is the mean observed frequency divided by the mean matched expectation. One-sided p values come from 1,000 replicates in which each pair is replaced by one random matched pair (200 replicates for the co-clustering test).

| set | n | vs random, same distance | vs TF-bound beads matched for distance (±2 beads) and class |
|---|---|---|---|
| Peakachu 0.7 loops (10 kb bins; positive control) | 175 | **1.34×, p < 0.001** | — |
| Cicero hub-component edges | 24 | **3.02×, p < 0.001** | 0.94×, p = 0.66 |
| Shared clique edges (≥2 TFs, >25 kb) | 58 | **3.19×, p < 0.001** | 0.99×, p = 0.51 |
| Cicero step-1 pairs (>25 kb) | 1,832 | **2.65×, p < 0.001** | 0.97×, p = 0.96 |

The brief mentions 55 shared edges. The locus file (`results_3d_model/out/shared_edges.tsv`) has 58 shared edges over 25 kb with both ends in the locus, and all 58 are used.

**Rosette / co-clustering.** The 9 hub cores come from `v2/highlighted_cores.tsv`.
* **Main DBSCAN on TFs (ε 1.6σ, min 3):**
  * The TFs merge into 1–2 condensates per conformation, with about 88% of TFs in the largest one.
  * All 9 hub cores fall in one cluster in most conformations: ≥3 in 100%, ≥5 in 98.5%.
  * Random class-matched sets do the same (≥3 in 99.98%).
  * Hub-core pairs share a cluster 0.86 vs 0.76 for matched bound pairs (1.13×, p = 0.005, 36 pairs). The effect is small because nearly everything is in the same condensate.
* **Strict DBSCAN (ε 1.25σ, min 4; about 12 clusters per conformation):**
  * Hub-core pairs co-cluster 0.047 vs 0.042 (1.14×, p = 0.11).
  * The largest number of hub cores in one cluster averages 2.04, vs 2.17 for random sets (p = 0.68).
  * **≥3 hub cores in one cluster in 18.7% of conformations (random sets 27%); ≥5 in 0.5%.**
  * The representative conformation is the most extreme case: 7 of 9 hub cores in one strict cluster.

Results at the other strengths are in `analysis/validation.tsv` and are qualitatively the same.

## Figure (`figure/`; v3 Illustrator style)
* Arial 7 pt (6 pt in crowded spots). SVG text is live (`svg.fonttype none`); PDFs use fonttype 42.
* Raster parts are separate PNGs in `figure/raster/`. The `*_linked.svg` files link to them, so keep `panels/` and `raster/` side by side.

| file | content | size (mm) |
|---|---|---|
| `panels/1_conformation(_linked/_render_only/_labels_only).svg` | Representative conformation (conf 8000 = trajectory 159, frame 50); see below | 108 × 87.8 |
| `panels/2_split_matrix(_linked).svg` | Hi-C ICE (upper) vs simulation (lower), each log10 and scaled to its own 1–99th percentile; P(s) below | 62 × 98 |
| `panels/3_contacts.svg` | log2(contact / matched expectation) per pair (pseudo-count 1/n_conf); bar = median pair; numbers = aggregate ratio and p | 100 × 62 |
| `panels/4_cocluster.svg` | Left: P(same cluster) for 36 hub-core pairs vs matched bound pairs, main and strict DBSCAN. Right: per-conformation largest number of hub cores in one strict cluster | 96 × 58 |
| `panels/5_gallery.svg` | 6 random conformations (different trajectories); a 600 dpi PNG is not needed here | 108 × 76 |

**Panel 1 details:**
* PyMOL ray trace with a transparent background: 3600 × 3000 px rendered, 1831 × 1902 px cropped, placed at 69.1 mm, which is **673 dpi**.
* Grey translucent tube for the chain.
* Translucent blue spheres for TFs in strict clusters.
* Dark spheres for the 9 hub cores, with vector labels.
* Cicero hub-component edges in their clique colours (#E69F00 / #56B4E9 / #009E73 / #CC79A7). They are drawn whether or not the two ends are in contact.

The PyMOL session and PDB are `render/representative.pse` and `representative.pdb` (1σ = 10 Å; the B-factor holds the cluster id + 1).

## Files
* `inputs/`: `beads.tsv`, `hic_10kb.npz` (validation only), `pairs_cicero.tsv`, `pairs_loops.tsv`.
* `analysis/`:
  * `sweep_summary.tsv`, `validation.tsv`, `validation_pairs.tsv`, `ps.tsv`;
  * `sim_10kb_eps*.npy` (10 kb contact probability), `contact_bead_best.npy` (bead level, 5 kT);
  * `rosette*_eps*.npz`, `representative.{npz,json}`.
* `render/`: PNGs, the PSE, the PDB, and projections for the labels.
* `scripts/`: 01–05 plus the sbatch files.
* Trajectories are on Longleaf only: `sim/eps{5,6.5,8}/traj*.npz` (600 × 50 conformations, 353 MB).

## Caveats
* **The model does not separate TF co-binding from binding density.** Cicero edges (hub, shared and step-1) contact each other about 3× more often than random pairs at the same distance. That enrichment disappears against TF-bound bead pairs matched for distance and class (0.94–0.99×). In this model, Cicero partners are close only because both ends are strongly bound, not because of anything specific to the pair. The same confound was seen in the PASTIS check.
* **Agreement with Hi-C is weak.**
  * O/E Spearman is 0.11; raw Spearman is 0.36 and is mostly the distance decay.
  * P(s) matches Hi-C up to about 200 kb but flattens beyond about 300 kb, as expected for a confined equilibrium globule; Hi-C keeps decaying.
  * Peakachu loops are only 1.34× enriched (positive control, p < 0.001).
  * There is no loop extrusion, so CTCF/cohesin loops and TAD boundaries are not expected to be reproduced.
* **Binding is dense.** 54% of beads are binding beads, because the lab sc MACS2 peaks are loose and summits mostly track openness. With 200 always-on TFs at φ = 0.1, this gives one or two large condensates rather than discrete rosettes. The DBSCAN-1.6σ rosette metric is therefore saturated (≥3 hub cores together in 100% of conformations, and the same for random sets).
  * With strict clustering, a ≥3-core "rosette" appears in **18.7%** of conformations (≥5 in 0.5%), which is *below* random class-matched bound beads (27%).
  * The representative image (7/9 cores together) is the most extreme case out of 10,000 conformations, not a typical one.
* **Equilibration is limited.** The potential energy per particle still drifts by about 1.5% between frames 1–10 and 41–50 at 5 kT (−2.77 → −2.81 kT). The run is 1,000τ per trajectory, shorter than the chain's relaxation time. The 50 frames within one trajectory are correlated (10τ apart), so the 200 independent trajectories are the effective sample.
* **Simplifications:**
  * TFs are always active (Brackley's switching TFs limit cluster growth, and that is not modelled).
  * One TF species.
  * Classes come from summit counts only.
  * Bead-level contacts at the 2σ cut-off are sparse for long-range pairs, so per-pair ratios are noisy; the aggregate ratio is the statistic used.
