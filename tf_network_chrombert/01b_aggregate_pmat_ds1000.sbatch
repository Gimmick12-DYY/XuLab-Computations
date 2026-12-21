#!/bin/bash
#SBATCH --job-name=tfnet_agg_ds
#SBATCH --output=/work/users/d/y/dyy12/XuLab/tf_network_chrombert/logs/agg-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/tf_network_chrombert/logs/agg-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=2:00:00
set -euo pipefail
X=/work/users/d/y/dyy12/XuLab
OUT=/work/users/d/y/dyy12/XuLab/results_293T_analysis/tf_network_chrombert
export TMPDIR=$OUT/tmp; mkdir -p $TMPDIR
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cicero
Rscript $X/tf_network_chrombert/01_aggregate_pmat.R $X/data/TF1000cells.pmat.mtx.rds $X/data/TF1000cells.meta.csv $OUT/inputs 1000
