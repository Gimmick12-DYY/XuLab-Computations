#!/bin/bash
#SBATCH -p general
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal/out/logs/%x_%j.log
# m85: run one step. Arguments: conda env (cobinding | snapatac2), script, then its arguments.
cd /work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal
module load samtools 2>/dev/null
export PYTHONPATH=/work/users/d/y/dyy12/envs/pptx_pydeps
e=$1; shift
[ "$e" = snapatac2 ] && unset PYTHONPATH
/work/users/d/y/dyy12/conda/envs/$e/bin/python -u "$@"
