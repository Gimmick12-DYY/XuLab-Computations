# chr16p11.2 3D model, v2 figure (no refit)

Reuses the PASTIS PM2 best model and top-10 ensemble from ../out/model_include (see ../README.md). Written 2026-10-26.

* Render: Longleaf job 6692947 (1 CPU, 8 GB, 3.4 min), env /work/users/d/y/dyy12/envs/pymol3d (conda-forge pymol-open-source 3.1, Python 3.11).
  Command: `sbatch --export=ALL,STAGE=render scripts/run_v2.sbatch`. Earlier tries: 6692452 (crashed after 22 s, matplotlib API) and two short low-res srun checks.
* Figure stage (matplotlib, Arial): `python scripts/v2_figure.py --stage figure ...`, run on the Mac from copies of the small inputs (Longleaf has no Arial); the PNG/PDF were then copied here.

## Panels
* A: 10 kb split map, WT ICE Hi-C above the diagonal, model below (mean over top-10 models of d^alpha, alpha = -1.66). Both halves rank-normalised over fitted bin pairs; gap bins grey. Spearman 0.865 (ensemble contacts vs ICE, fitted pairs).
* B: PyMOL ray trace (ray_trace_mode 1, ambient occlusion, perspective, 3000 x 2400 px). Interpolating cubic spline through the 182 beads, resampled every 3.8 A at 15 A per 10 kb bead, drawn as a cartoon tube coloured by genomic position (viridis); gap = small light-grey spheres. Camera: coordinates rotated onto the PCA axes of the 23 hub-component nodes, view down PC3 (PC1 horizontal, PC2 vertical). Spheres: 9 promoter-hub cores (10 genes). Cylinders: the 24 hub-component shared edges (hub_chr16_edges.tsv), coloured by clique group (13 groups = edges linked through a common TF clique id, Okabe-Ito colours cycling). Labels are drawn in matplotlib from projected bead coordinates (pymol/projection.tsv, from get_view).
* C: genomic-position bar, RefSeq genes (only highlighted promoters labelled), TF count per bin (MACS2 q<0.05; highlighted bins dark), 24 shared-edge arcs (above, clique colours), 175 Peakachu 0.7 loops (below, grey).
* D: distance ratio vs genomic-distance-matched random pairs (best model; same numbers as v1), inset = top-10 ensemble after Procrustes onto the best model, same projection as B.

## Highlighted cores
ALDOA, TBX6, ZNF771, DCTPP1, ZNF688, FBRS/PRR14 (same 10 kb bin), SRCAP, PHKG2, FBXL19. All are labelled promoter cores (>=5 TFs' cliques) that are nodes of the hub component. Left out: MYL11 (as requested), two cores with '?' labels, and three distal cores (no promoter gene).

## Files
chr16p11.2_3d_model_v2.{png,pdf}, pymol/{render.png, model.pse, model.pdb, view.json, projection.tsv}, highlighted_cores.tsv, hub_edges_with_groups.tsv, model_pca_angstrom.npy, scripts/{v2_figure.py, run_v2.sbatch}.
