#!/bin/bash
#SBATCH -p general
#SBATCH -t 4:00:00
#SBATCH --mem=64g
#SBATCH -J fig3pdf
#SBATCH -o /work/users/d/y/dyy12/logs/fig3pdf_%j.log
# Figure 3 editable-PDF export (2026-12-11): re-run every committed Figure 3 plotting script that is quick; each writes its own PDF
# (matplotlib, pdf.fonttype 42, Arial). The long Hi-C locus screens run as separate jobs (see run_fig3_pdf_export_screens.sbatch).
source ~/.bashrc
X=/work/users/d/y/dyy12/XuLab; F3=$X/figures/Figure3; S=$X/paper_figures/figure3/source_scripts
conda activate cobinding
cd $X/paper_figures/figure3 && python make_figure3.py && python check_outputs.py | tail -2
conda activate hic
cd $F3
python scripts/pair_classes.py checks/pair_classes > checks/pair_classes/pdf_export.log 2>&1 && echo pair_classes ok
ROWS="RBBP4 pairs,RBBP4 MCC edges" STEM=pair_classes_rbbp4 python scripts/pair_classes.py checks/pair_classes_rbbp4 > checks/pair_classes_rbbp4/pdf_export.log 2>&1 && echo pair_classes_rbbp4 ok
python $S/hic_rbbp4_chr6_histone_panel.py checks/hic_rbbp4_locus_v3 && echo chr6 ok
python $S/rbbp4_mcc_apa.py checks/rbbp4_apa > /dev/null && echo apa ok
python $S/go_gene_tf_counts.py checks/go_gene_tf_counts > /dev/null && echo go_gene_tf_counts ok
python $S/go_pooled_loo.py checks/go_pooled_robustness > /dev/null && echo go_pooled ok
python $S/hic_rbbp4_locus_screen.py checks/hic_rbbp4_locus > /dev/null && echo v1 loci ok
