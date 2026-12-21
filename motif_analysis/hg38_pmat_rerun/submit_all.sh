#!/bin/bash
# Submits the hg38 de novo rerun, both rankings and the summary, chained by dependency.
#   bash /work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun/submit_all.sh
set -euo pipefail
D=/work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun
dn=$(sbatch --parsable --array=0-44 $D/run_denovo_hg38.sbatch)
rn=$(sbatch --parsable --array=0-44 -d afterany:$dn --export=ALL,WHICH=new $D/run_rank_hg38.sbatch)
ro=$(sbatch --parsable --array=0-44 --export=ALL,WHICH=old $D/run_rank_hg38.sbatch)
sm=$(sbatch --parsable -d afterany:$rn:$ro -J motif_hg38_summary -c 2 --mem=8G -t 1:00:00 \
  -o $D/logs/summary-%j.out -e $D/logs/summary-%j.err \
  --wrap "source \$(conda info --base)/etc/profile.d/conda.sh; conda activate /work/users/d/y/dyy12/conda/envs/tf_complex; PYTHONDONTWRITEBYTECODE=1 python $D/summarize_rerun.py")
echo "denovo=$dn rank_new=$rn rank_old=$ro summary=$sm"
