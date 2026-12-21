#!/bin/bash
#SBATCH --job-name=raw_cdbk
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/raw_codebook/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/raw_codebook/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#
# Raw-data AME vs Codebook top1 for the 11 Codebook-rescued TFs, OCR background built
# the same way as the imputed OCR run (union ATAC mask, open minus own regions +500 bp,
# 200 bp recentre, GC match, AME --scoring avg --control). Raw foreground is restricted
# to open bins so the universe matches the open-masked imputed data.
#   tasks 0-10  = peaks (lab raw MACS2 q<0.05), tasks 11-21 = bins (top 20k raw bins)
#   sbatch --array=0-21 motif_analysis/raw_codebook/run_raw_codebook.sbatch
# Region prep: prep_raw_regions.py; enrichment: motif_enrichment.sbatch (unchanged).

set -euo pipefail

X=/work/users/d/y/dyy12/XuLab
D=${X}/motif_analysis/raw_codebook
PEAKS_DIR=/vast/som/xujie_lab/TAGATG-293T/bigwig/peaks   # read-only
TF_LIST=(znf507 mbd3 znf703 glyr1 flywch1 znf367 znf746 pogk zbtb40 znf606 znf503)
N=${#TF_LIST[@]}
IDX=${SLURM_ARRAY_TASK_ID:?array task id}
if (( IDX < N )); then REGION=peaks; TF=${TF_LIST[$IDX]}; else REGION=bins; TF=${TF_LIST[$((IDX-N))]}; fi

OUT_ROOT=${X}/motif_analysis/motif_raw_codebook/${REGION}
OUT=${OUT_ROOT}/${TF}
case "${OUT}" in /vast/*) echo "refusing to write under /vast" >&2; exit 1 ;; esac
mkdir -p "${OUT}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate data_prep
export PYTHONDONTWRITEBYTECODE=1

set +e
python "${D}/prep_raw_regions.py" --mode "${REGION}" --tf "${TF}" \
  --matrix-dir "${X}/unified/work/${TF}/mm" \
  --narrowpeak "${PEAKS_DIR}/TF.${TF^^}_peaks.q005.narrowPeak" \
  --open-bed "${X}/data/HEK293T_ATAC_union3.bed.gz" \
  --out-dir "${OUT}" --top-n 20000 --min-peaks 200
rc=$?; set -e
if (( rc == 3 )); then
  echo "${TF}" >> "${OUT_ROOT}/skipped_insufficient_peaks.txt"; exit 0
elif (( rc != 0 )); then exit "${rc}"; fi
[[ -s "${OUT}/${TF}.background.bed" ]] || { echo "missing background" >&2; exit 1; }

export ROOT_DIR=${X} MOTIF_DIR=${X}/motif_analysis DOWN_DIR=${X}/downstream
export TFS="${TF}" ALL_TFS=1 SKIP_HOMER=1 BG_MODE=ocr REGION OUT_ROOT
export IMPUTE_DIR=${X}/unified/work/${TF}/mm
export HOCOMOCO_MEME=${X}/motif_analysis/cache/motifdb/codebook_top1.meme
export SLURM_ARRAY_TASK_ID=0
exec bash "${X}/motif_analysis/slurm/motif_enrichment.sbatch"
