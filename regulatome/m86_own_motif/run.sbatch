#!/bin/bash
#SBATCH -p general
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m86_own_motif/out/logs/%x_%j.log
# m86: own motif in own peaks
cd /work/users/d/y/dyy12/XuLab/regulatome/m86_own_motif
export PYTHONPATH=/work/users/d/y/dyy12/envs/pptx_pydeps
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python -u "$@"
