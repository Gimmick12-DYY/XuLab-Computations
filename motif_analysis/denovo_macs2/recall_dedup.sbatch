#!/bin/bash
#SBATCH --job-name=dnm_recall
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#
# Re-call the lab's per-TF peaks with PCR duplicates removed. Same MACS settings as the lab
# run (callpeak -f BED -g hs -p 0.01 --nomodel --shift -75 --extsize 150 --call-summits, no
# control) but on reads deduplicated per cell: a read is a duplicate when chrom, 5' end,
# strand and cell barcode all match (the same position in different cells is kept).
# In the lab's CTCF strong sites 25% of reads were same-cell duplicates.
# Reads (read only): /vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.<TF>.bed.gz
#   TFS="CTCF NRF1 ..." sbatch --array=0-N motif_analysis/denovo_macs2/recall_dedup.sbatch
set -euo pipefail
D=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2
OUT=${OUT:-${D}/out_dedup}
FRAG=/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment
read -r -a TF_ARR <<< "${TFS:?set TFS}"
TF=${TF_ARR[${SLURM_ARRAY_TASK_ID:-0}]}
O=${OUT}/macs/TF.${TF}; mkdir -p "${O}"
export TMPDIR=${OUT}/tmp/${TF}; mkdir -p "${TMPDIR}"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep

# 5' end key: + strand start, - strand end-1
zcat "${FRAG}/TF.${TF}.bed.gz" \
  | awk 'BEGIN{OFS="\t"}{p=($6=="+")?$2:$3-1; k=$1":"p":"$6":"$4; if(!(k in s)){s[k]=1; print}}' \
  > "${TMPDIR}/TF.${TF}.dedup.bed"
N_ALL=$(zcat "${FRAG}/TF.${TF}.bed.gz" | wc -l); N_DD=$(wc -l < "${TMPDIR}/TF.${TF}.dedup.bed")
echo -e "${TF}\t${N_ALL}\t${N_DD}" >> "${OUT}/dedup_counts.tsv"
echo "[$(date +%T)] ${TF}: ${N_ALL} reads -> ${N_DD} after per-cell dedup"

macs3 callpeak -t "${TMPDIR}/TF.${TF}.dedup.bed" -f BED -n "TF.${TF}" -g hs -p 0.01 \
  --nomodel --shift -75 --extsize 150 --keep-dup all --call-summits --outdir "${O}" 2> "${O}/macs3.log"
rm -rf "${TMPDIR}"
echo "[$(date +%T)] ${TF}: $(wc -l < "${O}/TF.${TF}_peaks.narrowPeak") peaks"
