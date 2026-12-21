# M1 binding layer (elements_final.bed, 159,965 elements, hg38)

Pipeline: m1_prep.sbatch (prep_maps.py: element x 1 kb bin map, OmniATAC Tn5 cuts from the 4 replicate tagAligns) ->
m1_count.sbatch (count_tf.py, array of 79: raw read 5' ends per element, imputed cell calls per element) ->
m1_fit.sbatch (fit_binding.py + sanity.py). variant_noloo.py = check without the panel term.

## Outputs
- counts/<TF>.npz (raw, imp), counts/<TF>.json (reads, cells, in-element reads), counts/atac_counts.npz, counts/element_bin_map.npz
- binding.npz: elements x 79 matrices raw, mu, B_lfc = log2((obs+0.5)/(exp+0.5)), B_pr (Pearson residual), z_lfc,
  imp_cpm, B_imp, B_blend_k3000/k10000/k30000, atac_cpm, raw_cpm (tfs, element_id included)
- tf_fits.tsv: per-TF NB fit (alpha, coefficients, deviance explained), reads, cells, blend weights
- sanity_bulk_auroc.tsv, sanity_ctcf_motif.tsv, sanity_hot.tsv, sanity_variant_noLOO.tsv

## Model
NB2 GLM by IRLS (moment estimate of alpha): count ~ offset(log reads) + log1p(ATAC CPM) + log1p(LOO panel CPM) + log(width).
LOO panel = mean CPM of the other 78 TFs (equal weight per TF). B_imp = z-scored log2((imputed CPM+1)/(LOO imputed CPM+1)).
Blend = w*z(B_lfc) + (1-w)*B_imp, w = cells/(cells + k).

## Result (2026-10-27): raw obs/exp carries no element-level specificity
Median AUROC vs bulk peaks (7 TFs): ATAC 0.870, raw CPM 0.639, B_lfc 0.487, B_lfc without the panel term 0.485,
B_imp 0.572, B_blend (k=10k) 0.559. CTCF motif in the top 1,000: ATAC 34%, raw CPM 38%, B_lfc 23%, background 21%.
The HOT correction cuts multi-TF elements (max 7 TFs per element vs 72 uncorrected) only because it removes the signal.
Only 11-20% of reads per TF fall in elements; most TFs have < 1 read per element.
