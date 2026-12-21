# Hybrid model: TF bridging + Hi-C loop restraints (chr16:29.73–31.55 Mb, hg38)

Run on Longleaf on 2026-10-28. The jobs were array 7131890 (20 tasks × 10 trajectories, 1 CPU, 4 GB) and analysis 7131891. The full folder is `/work/users/d/y/dyy12/XuLab/results_3d_model/tf_polymer_hic/`; the trajectories (sim/) are on Longleaf only.

## Model
**TF bridging:** identical to v2 (`../tf_polymer_v2`), with no changes.
- 910 beads of 2 kb each.
- The same 140 sticky beads and 6 TF species.
- 200 TFs switching at k_sw = 1e-3/τ, attraction ε = 16 kT.
- Spherical confinement at φ = 0.1; Langevin dynamics with dt = 0.01τ.

**Added: loop restraints** (`scripts/01_prep_hyb.py`, `02_simulate_hyb.py`).
- **Loop set:** the union of Peakachu WT 0.7 loops at 5 kb and 10 kb with both anchors in the window, 187 calls in total.
  - De-duplicated when both anchor beads lie within ±5 beads of an already-kept loop (kept in order of Peakachu score).
  - Loops with anchors fewer than 3 beads apart are dropped.
  - This leaves **165 restraints**, spanning 36–1,190 kb (median 254 kb).
  - Anchor bead = the bead holding the anchor centre.
- **Spring:** a harmonic bond kl·(r − r0)² with r0 = 1σ and kl = 10 kT/σ².
  - It is ramped linearly from 0 over the first 20,000 equilibration steps.
- **On/off:** each loop is ON for a whole trajectory with probability p_on, drawn independently in each trajectory.
  - p_on = 0.2 + 0.6 × the rank percentile of the loop's ICE O/E at its 10 kb pixel (median O/E 2.6).
  - On average about 80 of the 165 loops are ON.
- **Sampling:** as in v2. Each trajectory runs 500τ of equilibration, then keeps 50 frames 10τ apart; 200 trajectories give 10,000 conformations.

## Validation (hybrid vs v2 at 16 kT)
The Hi-C loops are now inputs, so they are no longer an independent check. They are reported only as a sanity check: 8.3× enriched in the hybrid vs 1.7× in v2.

| metric | v2 (TF only) | hybrid (TF + loops) |
|---|---|---|
| Spearman raw, restrained-loop pixels ±1 bin excluded | 0.35 | **0.46** |
| Spearman O/E, loop pixels excluded (13,059 of 14,322 pairs) | 0.11 | **0.23** |
| Spearman O/E, all pixels | 0.14 | 0.33 |
| Hub edges vs same-distance / vs TF-bound matched | 8.4× / 0.89× | 4.6× / 1.03× (p = 0.38) |
| Shared edges vs same-distance / vs TF-bound matched | 9.9× / 1.04× | 5.0× / 1.10× (p = 0.11) |
| Cicero step-1 vs same-distance / vs TF-bound matched | 6.2× / 1.00× | 3.3× / 1.02× (p = 0.15) |
| ≥3 hub cores in one flower vs matched null | 62% vs 70% | 62% vs 64% (p = 0.59) |
| Hub-core pairs co-clustered vs matched | 1.02× (p = 0.29) | 1.21× (p = 0.01) |
| TF clusters per conformation; median TFs per cluster | 7.6; 7 | 6.6; 6 |

- **P(s):** the loops add long-range contacts. The hybrid P(s) lies above Hi-C beyond about 300 kb, further from Hi-C than v2 is there.
- **Petals on a restrained loop:** only 5.4% of hub-flower petals have both ends on a restrained loop that is ON. Most petals remain TF-only loops.

## Figure
**Hub flower** (`figure_hub_flow/`, same style as 4E):
- `hub_flow_selected(_ghost)` is the selected conformation, 5124.
  - It has 15 of 23 hub elements and 11 of 24 shared edges in one flower, with 6 petals.
  - It is in the top 0.18% of conformations.
- `hub_flow_typical(_ghost)` is a typical conformation, 1071: the median, with 6 elements, 2 edges and 6 petals, 1 of them on a loop.
- **Drawing conventions:**
  - Restrained loops that are ON and have both ends in the flower are drawn as dark-grey dashed chords.
  - The mini-track shows all restrained loops as grey arcs below the axis (dark = ON in that trajectory).
  - `*_schematic` labels each petal "Hi-C loop" or "TF only".
- **Formats:** SVG/PDF with live Arial text, `_linked.svg` files, and 600+ dpi transparent PNGs in `raster/`.

**Comparison:** `figure_compare/v2_vs_hybrid.svg/pdf` shows P(s), Spearman with loop pixels excluded, Cicero enrichment vs both nulls, and the hub-flower metrics.

## Caveats
- **Loops are inputs.** Any agreement at loop pixels is built in; only the non-loop pixels and the Cicero tests remain independent.
- **The ON/OFF probability is a modelling choice.** Its mapping from O/E to 0.2–0.8 is arbitrary, and it is fixed per trajectory rather than dynamic. There is no loop extrusion, so loop extrusion and CTCF orientation are not modelled.
- **Loops do not create Cicero specificity.** Cicero partners are still only about 1.0–1.1× vs TF-bound matched pairs. Hub-core pairs co-cluster slightly more (1.21×, p = 0.01), but ≥3 hub cores in one flower is not above the matched null (62% vs 64%).
- **The selected conformation is extreme (0.18%).** Use the typical one when describing what the ensemble looks like.
