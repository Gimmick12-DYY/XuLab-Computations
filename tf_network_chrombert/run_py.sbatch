#!/bin/bash
#SBATCH --output=/work/users/d/y/dyy12/XuLab/tf_network_chrombert/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/tf_network_chrombert/logs/%x-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# usage: sbatch -J name run_py.sbatch script.py [args]
set -euo pipefail
OUT=/work/users/d/y/dyy12/XuLab/results_293T_analysis/tf_network_chrombert
export TMPDIR=$OUT/tmp MPLCONFIGDIR=$OUT/tmp/mpl XDG_CACHE_HOME=$OUT/tmp/cache PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p $TMPDIR $MPLCONFIGDIR $XDG_CACHE_HOME
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/tf_complex
cd /work/users/d/y/dyy12/XuLab/tf_network_chrombert
python -u "$@"
