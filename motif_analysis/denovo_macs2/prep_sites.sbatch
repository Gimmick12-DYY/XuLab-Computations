#!/bin/bash
#SBATCH --job-name=dnm_prep
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#
# De novo on lab hg38 MACS2 peaks, step 1: strict TF-specific sites + open-
# chromatin background for all 79 TFs (prep_sites.py). Read-only on /vast.
#   sbatch motif_analysis/denovo_macs2/prep_sites.sbatch
set -euo pipefail
ROOT=/work/users/d/y/dyy12/XuLab
D=${ROOT}/motif_analysis/denovo_macs2
OUT=${OUT:-${D}/out}
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
export PATH=/nas/longleaf/rhel9/apps/bedtools/2.31.1/bedtools2/bin:${PATH}
export TMPDIR=${OUT}/tmp; mkdir -p "${TMPDIR}"

python "${D}/prep_sites.py" \
  --macs2-root "${MACS_ROOT:-/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2}" \
  --out-root "${OUT}/sites" \
  --blacklist "${ROOT}/downstream/cache/hg38-blacklist.v2.bed.gz" \
  --homer-annotation /nas/longleaf/rhel9/apps/homer/5.1/data/genomes/hg38/hg38.basic.annotation \
  --atac "${ROOT}/data/HEK293T_ATAC_union3.bed.gz" \
  --min-logp "${MIN_LOGP:-5}" --shared-frac "${SHARED_FRAC:-0.5}" --top-n "${TOP_N:-5000}"
