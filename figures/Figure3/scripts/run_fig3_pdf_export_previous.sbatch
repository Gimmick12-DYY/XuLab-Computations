#!/bin/bash
#SBATCH -p general
#SBATCH -t 1:00:00
#SBATCH --mem=16g
#SBATCH -c 1
#SBATCH -J fig3prev
#SBATCH -o /work/users/d/y/dyy12/logs/fig3prev_%j.log
# Figure 3 editable-PDF export of seven earlier plots (2026-12-11). Each plot is re-run from its committed script through
# pdf_export_runner.py (pdf.fonttype 42, Arial; every PNG/SVG the script saves is also saved as a PDF from the same figure).
# The scripts are copied into a mirror of their Mac folder layout under $W, so their relative paths resolve; input tables
# were copied there from the Mac folders the plots were first made in. Outputs go to $OUT (PDF_EXPORT_OUTDIR), so no
# earlier figure is overwritten. The three results_3d_model scripts read back their own SVGs, so they run without the
# redirect and write into their folders inside the $W mirror (figure_final/, figure_loopedges_flower_v3/, figure_simple/).
# No content is changed.
source ~/.bashrc
X=/work/users/d/y/dyy12/XuLab; RUN=$X/figures/Figure3/scripts/pdf_export_runner.py
W=/work/users/d/y/dyy12/tmp_pdf_export/prev_plots; OUT=$W/out
PEAKS=/vast/som/xujie_lab/TAGATG-293T/bigwig/peaks          # read only
SIM=$X/results_3d_model/tf_polymer_hicfirst/hicfirst/sim/eps0
HICIN=$X/hic/work_wt293t
conda activate hic
export FIG_FONT_DIR=/work/users/d/y/dyy12/fonts/arial
set -x
# scripts into the mirror (copies of the committed versions)
cp $X/cobinding/hub_figures/clique_edge_overlap/plot_edges.py $X/cobinding/hub_figures/clique_edge_overlap/plot_jaccard.py $W/hub/
cp $X/cobinding/hub_figures/shared_pairs/plot_tf_pair_clustered_byntf.py $W/hub/shared_pairs/
cp $X/cobinding/hub_figures/clique_edge_overlap/plot_jaccard_paletteC.py $W/root/hub_figures/basic/clique_edge_overlap/
cp $X/cobinding/hub_figures/descriptive/plot_s1d_split.py $W/desc/
cp $X/results_3d_model/se_sedb/scripts/19_final_browser.py $W/r3d/se_sedb/scripts/
cp $X/results_3d_model/tf_polymer_hicfirst/scripts/23_flower_kb_only.py $X/results_3d_model/tf_polymer_hicfirst/scripts/15_simple_figure.py $W/r3d/tf_polymer_hicfirst/scripts/
ln -sfn $X/hic/work_wt293t/loops/ourrun_tf_loops_0.7_pad30kb_perm10000/null $W/desc/null
mkdir -p $W/r3d/se_sedb/model/inputs $W/r3d/se_sedb/figure_final; ln -sfn $X/results_3d_model/se_sedb/model/inputs/hic_10kb.npz $W/r3d/se_sedb/model/inputs/hic_10kb.npz
# 4 clustered TF x shared-pair heatmap (n = 1,423)
cd $W/hub/shared_pairs && PDF_EXPORT_OUTDIR=$OUT/4_shared_pairs python $RUN plot_tf_pair_clustered_byntf.py
# 5 Hi-C loop support (D1 pairs + own null, D2 coverage bars, D3 RBBP4)
cd $W/desc && PDF_EXPORT_OUTDIR=$OUT/5_loop_support python $RUN plot_s1d_split.py
# 6 TF x TF shared-edge heatmap (purple) and the other plot_edges figures
cd $W/hub && PDF_EXPORT_OUTDIR=$OUT/6_shared_edges python $RUN plot_edges.py $W/hub/edges2
# 7 Jaccard with B1-B3 boxes: deck S3A version and palette C version
cd $W/hub && PDF_EXPORT_OUTDIR=$OUT/7_jaccard python $RUN plot_jaccard.py
cd $W/root && PDF_EXPORT_OUTDIR=$OUT/7_jaccard_paletteC python $RUN hub_figures/basic/clique_edge_overlap/plot_jaccard_paletteC.py
# 3 chr19 SE browser, deck slide 63 version (0.43-2.25 Mb)
cd $W/r3d/se_sedb && python $RUN scripts/19_final_browser.py $HICIN
# 1 + 2 loop-edge rosette and 3D structure (conformation 1506, slide version) and the simple Hi-C-constrained rosette (conformation 3338)
cd $W/r3d/tf_polymer_hicfirst && python $RUN scripts/23_flower_kb_only.py --base $W/r3d/tf_polymer_hicfirst --peaks $PEAKS --sim $SIM --figure --slide
cd $W/r3d/tf_polymer_hicfirst && python $RUN scripts/15_simple_figure.py --base $W/r3d/tf_polymer_hicfirst/hicfirst --sim $SIM --figure
ls -R $OUT; ls $W/r3d/se_sedb/figure_final $W/r3d/tf_polymer_hicfirst/figure_loopedges_flower_v3 $W/r3d/tf_polymer_hicfirst/figure_simple
