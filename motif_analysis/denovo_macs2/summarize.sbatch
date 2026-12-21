#!/bin/bash
#SBATCH --job-name=dnm_summary
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#
# De novo on lab hg38 MACS2 peaks, step 3: out/summary.tsv + out/novel_candidates.tsv
set -euo pipefail
D=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
python "${D}/summarize.py" --out-root "${OUT:-${D}/out}" --tfs "${D}/tfs.txt"
