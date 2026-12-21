# v2 TF-binding polymer with switching and TF species: chr16:29,730,000–31,550,000 (hg38)

This model was run on Longleaf on 2026-10-28. The full outputs are in `/work/users/d/y/dyy12/XuLab/results_3d_model/tf_polymer_v2/`. This Mac folder is a copy without the trajectories (354 MB, Longleaf `sim/` only).

TF binding is the only input. Hi-C, Peakachu loops and Cicero edges are held out and used only for validation. There is no loop extrusion.

## Jobs
| job | content | resources |
|---|---|---|
| 7099225 (array 0–29) | 3 strengths × 10 tasks × 20 trajectories (200 per strength), 50 conformations each | 1 CPU, 4 GB, ≤45 min each; all 30 COMPLETED |
| 7099226 | `03_analyze_v2.py` then `04_render_v2.py` | 1 CPU, 12 GB; COMPLETED in 6 min |

Environments: `envs/polysim` (OpenMM 8.1.2, CPU) and `envs/pymol3d`. The figure was built on the Mac with `scripts/05_figure_v2.py`.

## Model: what changed from v1 (`tf_polymer/`)
The chain, confinement, units and dynamics are the same as v1:
- 910 beads of 2 kb each, harmonic bonds, bending kb = 2 and WCA repulsion.
- Spherical confinement at φ = 0.1.
- Langevin dynamics with dt = 0.01τ: 500τ of equilibration, then 50 frames 10τ apart.

What is new in v2:
1. **Sparse binding** (`01_prep_v2.py`).
   - **Selection:** 140 of 910 beads (15.4%) bind TFs, down from 54% in v1. They are all 99 beads with summits from at least 5 TFs, which includes the 9 hub cores, plus the 41 strongest remaining beads by summed MACS2 −log10 q.
   - **No motif filter:** I did not use one, because there is no per-summit motif call for all TFs, and earlier tests found little motif specificity in the sc reads.
2. **TF species.**
   - **Grouping:** the 66 TFs with summits in those beads are grouped into 6 species by k-means on their binding profiles. The species contain 19, 19, 6, 14, 6 and 2 TFs.
   - **Binding rule:** a bead attracts species k if it carries a summit of any TF in group k (binary weight).
   - **Coverage:** the species bind 100, 108, 27, 128, 34 and 11 of the 140 binding beads.
3. **TF switching** (Brackley 2016).
   - **Setup:** 200 TFs, about 33 per species. Each TF flips between ON and OFF at k_sw = 1e-3 τ⁻¹ in each direction, so about 50% are ON at any time.
   - **Interactions:** an ON TF of species k attracts the binding beads of species k with a truncated LJ potential (cut-off 1.8σ, well depth ε). OFF TFs only repel (WCA).
   - **Rate choice:** in the Mac pilot, k_sw = 1e-2 τ⁻¹ dissolved clusters before they could form, so 1e-3 τ⁻¹ was used.
4. **Strength sweep:** ε = 8, 12 and 16 kT. **16 kT was chosen** by the best O/E Spearman against Hi-C.

| ε (kT) | Spearman raw | Spearman O/E | TF clusters per conformation | ON TFs clustered | median TFs per cluster | median beads per cluster | binding beads in a cluster |
|---|---|---|---|---|---|---|---|
| 8 | 0.410 | 0.127 | 7.4 | 66% | 7 | 29 | 74% |
| 12 | 0.361 | 0.118 | 7.7 | 67% | 7 | 29 | 78% |
| **16** | 0.384 | **0.144** | 7.6 | 68% | 7 | 30 | 79% |

TF clusters are found by DBSCAN on the ON TFs.
- **Primary setting:** ε = 1.6σ, min_samples = 4. I chose this because TFs bridged through chromatin sit about 1.5–2σ apart, so 1.25σ splits real clusters.
- **Sensitivity check:** ε = 1.25σ, min_samples = 4, reported alongside.
- **Bead membership:** a bead belongs to the cluster of the nearest clustered ON TF within 1.8σ.
- **Result:** v2 gives distinct flowers, about 7–8 per conformation, and the largest cluster holds about 19% of ON TFs. That is unlike v1's single blob.

## Validation at 16 kT (10,000 conformations)
A contact is two beads closer than 2σ. The ratio is mean observed divided by mean matched expectation. p values are one-sided, from 1,000 replicates (200 for the pair co-clustering test).

| set | n | vs random pairs at the same distance | vs binding-matched pairs (same distance ±2 beads, same class at each end) |
|---|---|---|---|
| Peakachu 0.7 loops (positive control) | 175 | 1.71×, p < 0.001 | — |
| Cicero hub-component edges | 24 | 8.4×, p < 0.001 | 0.89×, p = 0.88 |
| Shared clique edges | 58 | 9.9×, p < 0.001 | 1.04×, p = 0.26 |
| Cicero step-1 pairs | 1,832 | 6.2×, p < 0.001 | 1.00×, p = 0.43 |

The matching classes are: 0 = not a binding bead; for binding beads, 1 = fewer than 5 TFs, 2 = 5–9 TFs, 3 = 10 or more TFs.

**Hub flower** (9 hub cores from `v2/highlighted_cores.tsv`; the null is 1,000 random sets of binding beads matched by class, each drawn within ±50 beads of its core):

| clustering | ≥3 hub cores in one TF cluster | null | ≥5 hub cores | null | p (≥3) | pair co-clustering vs matched pairs |
|---|---|---|---|---|---|---|
| DBSCAN 1.6σ (primary) | **61.9%** of conformations | 70.5% | 4.5% | 7.0% | 0.90 | 0.124 vs 0.122 (1.02×, p = 0.29) |
| strict 1.25σ | 29.9% | 41.9% | 0.5% | 1.7% | 0.95 | 1.01×, p = 0.37 |

## Figure (`figure/`, v3 Illustrator style)
- **Format:** Arial 7 pt (6 pt in crowded places), live SVG text, PDF fonttype 42. Raster images are in `figure/raster/`. The `*_linked.svg` files link to them, so keep `panels/` and `raster/` side by side.
- **Representative conformation:** a *typical* hub flower. Among the conformations with ≥3 hub cores in one cluster, I took the median count (3) and then the conformation whose hub-cluster size is closest to the median. The result is conformation 299 (trajectory 5, frame 49).
  - Its hub flower has 14 TFs and holds ZNF771, ZNF688 and DCTPP1.
  - The conformation has 7 TF clusters in total.

| file | content | size (mm) |
|---|---|---|
| `panels/1_conformation(_linked/_render_only/_labels_only).svg` | full view: chain coloured by genomic position (viridis), hub-flower TFs dark blue (translucent), other clusters light blue, hub cores dark and labelled, Cicero hub edges in clique colours | 108 × 83.5; render 689 dpi |
| `panels/1b_zoom(_linked).svg` | zoom on the hub flower: chain within 3.5σ of the flower centre, i.e. the petals (66 beads, 29.74–31.00 Mb) | 84 × 64; render 768 dpi |
| `panels/2_split_matrix(_linked).svg` | Hi-C (upper) vs simulation (lower), 10 kb, with P(s) | 62 × 98 |
| `panels/3_contacts.svg` | contacts vs both nulls; loops as positive control | 100 × 62 |
| `panels/4_cocluster.svg` | hub-core pair co-clustering (1.6σ and 1.25σ); distribution of the largest number of hub cores in one cluster | 96 × 58 |
| `panels/6_clusters.svg` | TF clusters per conformation; TFs per cluster | 80 × 40 |
| `panels/5_gallery.svg` | 6 random conformations from different trajectories, each annotated with the number of hub cores together | 108 × 76 |

## Caveats
* **The flowers are real in the model, but hub cores are not special.**
  - TF switching and sparse binding give about 7–8 distinct TF clusters (rosettes) per conformation.
  - ≥3 hub cores share one flower in 62% of conformations, but random binding beads matched for TF class and position do so in 70%.
  - Hub-core pairs co-cluster no more often than matched pairs (1.02×).
  - Cicero partners are about 6–10× closer than random pairs at the same distance, but no closer than binding beads matched for class (0.89–1.04×).
  - Within this model, flowers form at strongly bound sites in general, not specifically at Cicero partners or hub cores.
* **TF species add little specificity.** One species (14 TFs) binds 128 of the 140 binding beads, because the sc MACS2 summits mostly track openness. The hub cores bind all or most species.
* **Hi-C agreement remains weak.** O/E Spearman is 0.144 (v1: 0.111). P(s) flattens beyond a few hundred kb because the polymer is confined. Peakachu loops are 1.71× enriched over random pairs at the same distance (v1: 1.34×).
* **The chosen strength is at the top of the sweep.** 16 kT is above the 3–8 kT range in the brief, because switching and sparse binding need stronger bonds for clusters to form. The selection by O/E is fairly flat (0.118–0.144).
* **Equilibration is limited.** Energy per particle still drifts from −3.92 to −4.00 kT between frames 1–10 and 41–50. Each trajectory is 1,000τ, and with k_sw = 1e-3 each TF switches only about once per trajectory. The 200 independent trajectories are the effective sample.
* **The binding beads are chosen by a threshold (140 beads).** I did not test other cut-offs.
