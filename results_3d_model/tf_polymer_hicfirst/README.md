# Hi-C-first models of chr16:29.73–31.55 Mb (hg38): Hi-C only, Hi-C + TF bridging, loops only

Run on Longleaf, 2026-10-29: array **7136520** (30 tasks: 10 per arm × 20 trajectories; 1 CPU, 4 GB, ≤45 min) + analysis
**7136521**. Folder `/work/users/d/y/dyy12/XuLab/results_3d_model/tf_polymer_hicfirst/` (trajectories there only).

## Method (data-driven restraint polymer, in the spirit of Zhang & Wolynes 2015 PNAS; Di Pierro et al. 2016 PNAS)
Chain, confinement and dynamics identical to v2 (910 × 2 kb beads, φ = 0.1, Langevin dt = 0.01τ, 500τ equilibration,
50 frames 10τ apart per trajectory). Restraints (`scripts/01_prep_hicfirst.py`, flat-bottom k·(r − r0)² for r > r0,
ramped in over 20,000 steps; each ON for a whole trajectory with probability p_on, re-drawn per trajectory):
* **Hi-C pixels:** every 10 kb ICE pixel 20 kb–1 Mb apart with O/E ≥ 2 (853), minus pixels on/next to a loop or red
  edge; a random 20% (176, seed 7) is **held out** and not restrained; 677 restrained between the central beads of
  the two bins, r0 = 1.5σ, k = 3, p_on = 0.1 + 0.5 × O/E rank (mean 0.35).
* **Loops:** the 165 Peakachu 0.7 loops of the hybrid run, r0 = 1σ, k = 10, p_on 0.2–0.8 by O/E rank.
* **Red edges:** the 18 hub shared clique edges on a 0.7 loop (browser figure), r0 = 1σ, k = 10, **always on**.
Arms: `hicfirst` (no TF attraction; 197 trajectories, 3 tasks timed out), `hicfirst_tf` (+ v2 TF bridging, 16 kT;
177 trajectories: 3 tasks crashed with NaN coordinates after part of their runs), `loops_only` (loops only; 200).

## Comparison on common held-out sets (`compare/model_comparison.tsv`, `scripts/12f_compare.py`)
| model | O/E held-out pixels | O/E unrestrained pixels | blue hub edges (5) vs dist / bound | held-out shared edges (29) | Cicero step-1 | ≥3 hub cores in one TF flower (null) |
|---|---|---|---|---|---|---|
| TF only (v2) | 0.18 | 0.13 | 6.8× / 0.72× | 10.4× / 1.08× | 5.9× / 0.99× | 62% (70%) |
| loops + TF | **0.28** | 0.29 | 3.2× / 0.66× | 5.0× / 1.07× | 2.7× / 0.84× | 62% (64%) |
| loops only | 0.10 | 0.29 | 1.7× / 1.15× | 1.3× / 0.92× | 1.0× / 0.67× | – |
| Hi-C first | 0.23 | **0.37** | 1.0× / 0.59× | 1.1× / 0.51× | 1.3× / 0.76× | – |
| **Hi-C first + TF** | 0.23 | **0.37** | 1.7× / 0.56× | 2.4× / 0.74× | 1.8× / 0.81× | 53% (44%, p = 0.05) |

Held-out edges = Cicero pairs whose 10 kb pixel (±1 bin) is not restrained in the Hi-C-first set (blue hub edges = the
hub edges not on a loop). Hub assembly (2σ single linkage of the 23 browser elements): Hi-C first 15.6 elements vs 7.0
for matched random binding-bead sets; Hi-C first + TF 16.7 vs 8.3; this is largely by construction (18 of the 24 hub
edges are always-on restraints).

**Choice:** by held-out Hi-C first: the two Hi-C-first arms tie on unrestrained pixels (0.37) and on held-out pixels
(0.23); loops + TF is higher on the 176 held-out pixels (0.28). Second criterion, held-out (blue/shared) edges: Hi-C
first + TF > Hi-C first. Best Hi-C-based model = **Hi-C first + TF**.

## Figures
* `hicfirst/figure_hub_flow/`: Hi-C-only hub (no TF core; hub = 2σ-linked browser elements), selected (conf 3902, 21/23
  elements, 20/24 edges, top 8.4%) and typical (conf 6740, 16/23, 15/24, 50%).
* `hicfirst_tf/figure_hub_flow/`: TF flower on the Hi-C hub, selected (conf 4233, 13/23 elements, 13/24 edges, 5 petals,
  1 closed by a loop/red edge; top 0.9%) and typical (conf 4700, 6/23, 4/24).
* Same 4E style: browser gene names, red/blue edge colours, viridis petals, browser-axis mini-track with loops below.
  SVG/PDF (live Arial), `_linked.svg`, 600+ dpi PNGs in `raster/`. `compare/model_table.svg/pdf`.

## Caveats
* Hi-C pixels, loops and red edges are inputs; agreement at those is built in. Only held-out pixels and unrestrained
  edges test the models; the held-out pixel set is small (176) and limited to high-O/E pixels.
* The hub assembles in the Hi-C-first models because its red edges are restrained; the unrestrained blue edges are not
  closer than distance-matched pairs without TFs (1.0×), and no model brings Cicero partners closer than TF-bound pairs
  matched for TF count.
* Restraint strengths, O/E threshold (2) and p_on mappings are choices, not fitted; no loop extrusion / CTCF orientation.
* Lost trajectories: 23 of 200 (Hi-C first + TF, numerical blow-ups) and 3 of 200 (Hi-C first, time limit).
