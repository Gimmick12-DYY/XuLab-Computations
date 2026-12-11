#!/bin/bash
#SBATCH -p general
#SBATCH -t 10:00:00
#SBATCH --mem=64g
#SBATCH -o /work/users/d/y/dyy12/logs/fig3pdf_screen_%j.log
# Figure 3 editable-PDF export, Hi-C locus screens (2026-12-11): one screen per job, chosen by $1 = v2 | v3 | tfs.
source ~/.bashrc; conda activate hic
X=/work/users/d/y/dyy12/XuLab; C=$X/figures/Figure3/checks; S=$X/paper_figures/figure3/source_scripts; cd $X
case "$1" in
  v2) python $S/hic_rbbp4_locus_screen_v2.py $C/hic_rbbp4_locus_v2 $C/hic_rbbp4_locus_candidates_v2.png ;;
  v3) python $S/hic_rbbp4_locus_screen_v3.py $C/hic_rbbp4_locus_v3 $C/hic_rbbp4_locus_candidates_v3.png ;;
  tfs) python $S/hic_locus_screen_tfs.py $C/hic_locus_other_tfs $C/hic_locus_other_tfs/candidates.png SOX4,NFYA,MBD3,MLX,XPA,NME2,ZNF507,GLYR1,E2F3,RBBP7,DDIT3,ZNF512B,ZIC2,HOXB9,HOXA10,FLYWCH1 ;;
esac
