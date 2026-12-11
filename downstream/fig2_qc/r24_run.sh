#!/bin/bash
# Round 24 driver (round13/SPEC24.md). Usage: bash r24_run.sh
set -euo pipefail
X=/work/users/d/y/dyy12/XuLab; D=$X/downstream/fig2_qc; L=$X/results_293T_analysis/fig2_qc/logs; PY=~/.conda/envs/cistopic/bin/python
SB="sbatch --parsable -p general -o $L/%x_%j.log"
a=$($SB -J r24a -c 1 --mem=16G -t 01:00:00 --wrap "module load bedtools/2.31.1; cd $D && $PY r24a_regions.py")
b=$($SB -J r24b -c 2 --mem=24G -t 04:00:00 --array=0-11 -d afterok:$a --wrap "module load samtools/1.21 bedtools/2.31.1; cd $D && $PY r24b_count_chip.py \$SLURM_ARRAY_TASK_ID")
c=$($SB -J r24c -c 1 --mem=64G -t 04:00:00 -d afterok:$a --wrap "cd $D && $PY r24c_count_raw.py")
d=$($SB -J r24d -c 1 --mem=32G -t 04:00:00 -d afterok:$b:$c --wrap "module load r/4.5.0; cd $D && $PY r24c_count_raw.py merge && Rscript r24d_deseq2.R chip && Rscript r24d_deseq2.R raw")
e=$($SB -J r24e -c 2 --mem=180G -t 24:00:00 -d afterok:$d --wrap "module load samtools/1.21 bedtools/2.31.1; cd $D && $PY r24e_tornado.py")
echo "regions=$a chipcounts=$b rawcounts=$c deseq2=$d tornado=$e"
