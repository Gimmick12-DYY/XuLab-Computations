# 3D model of the chr16p11.2 promoter hub (chr16:29,730,000-31,550,000, hg38)

Run 2026-10-25 on Longleaf (job 6625295, 1 CPU, 8 GB, 9 min). Folder: /work/users/d/y/dyy12/XuLab/results_3d_model/

## Inputs (read only)
| what | path |
|---|---|
| WT HEK293T Hi-C (GSE216399, SRR22020405), 10 kb, raw counts + ICE `weight` column | /work/users/d/y/dyy12/XuLab/hic/work_wt293t/coolers-hg38/HEK293TWT-MboI-R1-filtered.mcool::/resolutions/10000 (same file as the hub_chr16_browser figure) |
| Peakachu loops, score >=0.7, 5 kb U 10 kb | /work/users/d/y/dyy12/XuLab/hic/work_wt293t/loops/peakachu_{5000,10000}.loops.0.7.bedpe |
| Shared clique edges (>=2 TFs, with TF-clique ids) | inputs/top_shared_clique_edges.tsv (copy of ~/Desktop/HEK293T-ATGTAG/hub_figures/basic/clique_edge_overlap/top_shared_clique_edges.tsv, output of edge_overlap.py) |
| Anchor-hub cores (>=5 TFs' cliques) with promoter labels | inputs/anchor_hub_cores_promoter_labels.tsv (copy of ~/Desktop/HEK293T-ATGTAG/hub_figures/basic/anchor_hub_cores_promoter_labels.tsv) |
| Cicero step-1 pairs per TF (Our Run k=50) | /work/users/d/y/dyy12/XuLab/cobinding/work/ourrun_k50/<TF>/<TF>.peak_edges.tsv; RBBP4: cobinding/work/RBBP4_labpmat/RBBP4.peak_edges.tsv |
| Per-TF MACS2 peaks (hg38, q<0.05) | /vast/som/xujie_lab/TAGATG-293T/bigwig/peaks/TF.<TF>_peaks.q005.narrowPeak (79 TFs) |

## Method
* scripts/01_prep_locus.py: 182 bins of 10 kb. Bins kept if ICE weight finite and raw cis coverage >=20% of the locus median: 171 kept, 11 dropped (30.19-30.28 Mb gap + last bin 31.54 Mb); dropped bins are linearly interpolated after fitting and flagged (`interpolated`). 72.8% of fitted bin pairs have >=1 contact (112,418 contacts).
* scripts/02_pastis_pm2.py: PASTIS 0.5 (pip; built with SETUPTOOLS_USE_DISTUTILS=stdlib, `iced` symlinked to pastis/externals/iced) PM2 Poisson model, counts ~ Poisson(beta * b_i * b_j * d_ij^alpha), raw counts with bias b = 1/ICE weight. 50 random starts, each: random coordinates -> pastis MDS2 -> 5 rounds of (alpha, beta) / structure estimation; best by log-likelihood.
  * **Main model (`model_include`)**: likelihood over all fitted pairs including zero-count pairs (Varoquaux et al. 2014). pastis' own sparse objective silently drops zero-count pairs (27% of pairs here), so X/alpha steps use the same formula over all pairs (L-BFGS; beta profiled in closed form).
  * **Comparison (`model_pastis`)**: pastis' functions as shipped (nonzero pairs only). pastis' PM2.fit loop does not carry X between rounds, so the loop is written out with pastis' estimate_alpha_beta / estimate_X.
* RMSD: top 10 models by likelihood, each scaled to mean consecutive-bead distance = 1, Procrustes (rotation + reflection + translation), fitted bins only; median of the 45 pairs.
* scripts/03_quant_check.py: distinct 10 kb bin pairs of each set (same-bin and interpolated-bin pairs removed); 1000 random fitted bin pairs per pair with genomic distance within +-5 kb of the pair's span (set's own pairs excluded); ratio = 3D distance / median matched distance; statistic = median ratio; one-sided empirical p from 1000 replicate null medians.
* scripts/04_render.py: figure (PNG 300 dpi, PDF) + plotly HTML. Shared edges: 58 Cicero clique edges >25 kb shared by >=2 TFs with both ends in the locus (the browser figure hub_chr16_edges.tsv shows the 24 of these in its connected hub component). Clique group = connected components of edges that share a TF clique id (25 groups; Okabe-Ito colours cycle). Labels = promoter gene of the top 5 hub cores by TF count, >=150 kb apart ('?' labels skipped).
* run_model.sbatch runs all four steps for both variants.

## Results
| | main (zeros included) | pastis as shipped |
|---|---|---|
| alpha / beta | -1.66 / 2.31 | -1.52 / 2.91 |
| best seed | 45 | 12 |
| median pairwise RMSD, top 10 (IQR), bead steps | 1.88 (1.22-2.09) | 2.49 (2.08-2.82) |
| Spearman(3D distance, ICE contacts), all pairs | -0.862 | -0.824 |
| same, non-adjacent pairs | -0.857 | -0.818 |
| same, ranked within each diagonal (distance-corrected) | -0.571 | -0.570 |

Radius of gyration of the best model = 8.9 bead steps.

Quant check (main model; top 10 = median over the 10 best models):
| set | n bin pairs | median ratio (best) | p (best) | pairs closer than matched median | median ratio, top 10 | p, top 10 median (max) | models p<0.05 |
|---|---|---|---|---|---|---|---|
| shared clique edges | 55 | 0.910 | 0.019 | 69% | 0.914 | 0.024 (0.041) | 10/10 |
| Cicero step-1 pairs >25 kb, 21 TFs in the shared edges | 1390 | 0.945 | <0.001 | 58% | 0.942 | <0.001 | 10/10 |
| Peakachu 0.7 loops (positive control) | 174 | 0.642 | <0.001 | 98% | 0.632 | <0.001 | 10/10 |

pastis-as-shipped model: 0.919 (p=0.027; 8/10 models p<0.05), 0.948 (p<0.001), 0.644 (p<0.001).

## Caveats
* Consensus model from population Hi-C; not a single-cell structure. Units arbitrary.
* Loops are called from the same Hi-C the model is fitted to, so they are a sanity check, not independent validation.
* Shared edges and Cicero pairs are only ~5-9% closer than distance-matched pairs; these ends are promoters with many TFs (open, active), which are generally closer in 3D, so the test does not separate TF co-binding from activity/accessibility.
* Lab sc MACS2 peaks are loose and partly not TF-specific (see de novo motif run); bead TF counts mostly track openness.

## Outputs (out/)
bins.tsv, counts_raw.npz, shared_edges.tsv, cicero_pairs.tsv, loops.tsv; model_{include,pastis}/ (runs.tsv, models/X_seedNN.npy, top10_models.npy, best_model.tsv, model_qc.tsv, quant_check.tsv, quant_pairs_best.tsv, quant_null_best.npz); chr16p11.2_3d_model_{include,pastis}.{png,pdf,html}; pastis_run_*.log. Env: /work/users/d/y/dyy12/envs/pastis3d (venv on the hic conda env).
