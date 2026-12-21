#!/bin/bash
#SBATCH --job-name=dnm_denovo
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#
# De novo on lab hg38 MACS2 peaks, step 2 (one TF per array task, tfs.txt):
#   discovery (odd chr + X): HOMER vs the TF's open-chromatin bg (HOMER GC/CpG-
#     normalises it) + STREME vs a GC-matched bg FASTA
#   ranking (even chr, held out): AUROC/AUPRC of GC-matched pos vs neg
#   annotation: TOMTOM vs HOCOMOCO v12 + Codebook (+JASPAR), Codebook artifacts
#   sbatch --array=0-38%8 motif_analysis/denovo_macs2/run_denovo.sbatch
set -euo pipefail
ROOT=/work/users/d/y/dyy12/XuLab
M=${ROOT}/motif_analysis
D=${M}/denovo_macs2
OUT_ROOT=${OUT:-${D}/out}
HG38_FA=${ROOT}/downstream/cache/hg38.fa
MOTIF_DB=${M}/cache/motifdb/merged_human_motifs.meme
ARTIFACT_DB=${M}/cache/motifdb/codebook_artifacts.meme
THREADS=${SLURM_CPUS_PER_TASK:-4}

IDX=${SLURM_ARRAY_TASK_ID:-0}
TF=$(awk -v i=$((IDX + 1)) 'NR==i{print $1}' "${D}/tfs.txt")
[[ -n "${TF}" ]] || { echo "index ${IDX} out of range" >&2; exit 1; }
S=${OUT_ROOT}/sites/${TF}
O=${OUT_ROOT}/denovo/${TF}
mkdir -p "${O}"
export TMPDIR=${OUT_ROOT}/tmp/${TF}; mkdir -p "${TMPDIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
export PATH=/nas/longleaf/rhel9/apps/homer/5.1/bin:/nas/longleaf/rhel9/apps/meme/5.5.7/bin:/nas/longleaf/rhel9/apps/bedtools/2.31.1/bedtools2/bin:${PATH}

N_DISC=$(wc -l < "${S}/disc.bed")
if (( N_DISC < 200 )); then
  echo "[skip] ${TF}: ${N_DISC} discovery sites < 200" >&2
  echo -e "${TF}\t${N_DISC}" >> "${OUT_ROOT}/skipped_few_sites.txt"; exit 0
fi
echo "[$(date)] ${TF}: ${N_DISC} discovery sites, $(wc -l < "${S}/held.bed") held-out"

tofa() { bedtools getfasta -nameOnly -fi "${HG38_FA}" -bed "$1" -fo "$2"; }
tofa "${S}/disc.bed" "${O}/disc.fa";   tofa "${S}/bg_disc.bed" "${O}/bg_disc.fa"
tofa "${S}/held.bed" "${O}/held.fa";   tofa "${S}/bg_held.bed" "${O}/bg_held.fa"
python "${M}/scripts/gc_match_fasta.py" --fg "${O}/disc.fa" --bg "${O}/bg_disc.fa" \
  --out-bg "${O}/bg_disc.gc.fa"
python "${M}/scripts/gc_match_fasta.py" --fg "${O}/held.fa" --bg "${O}/bg_held.fa" \
  --out-fg "${O}/held.gc.fa" --out-bg "${O}/bg_held.gc.fa"

# ---- discovery ---------------------------------------------------------------
if [[ ! -s "${O}/homer/homerMotifs.all.motifs" ]]; then
  echo "[$(date)] ${TF}: HOMER"
  findMotifsGenome.pl "${S}/disc.bed" "${HG38_FA}" "${O}/homer/" -size given \
    -bg "${S}/bg_disc.bed" -p "${THREADS}" -len 8,10,12,16 -S 25 -olen 3 -cpg \
    -preparsedDir "${TMPDIR}/preparsed"
fi
if [[ ! -s "${O}/streme/streme.txt" ]]; then
  echo "[$(date)] ${TF}: STREME"
  streme --oc "${O}/streme" --dna --p "${O}/disc.fa" --n "${O}/bg_disc.gc.fa" \
    --nmotifs 10 --minw 6 --maxw 20 || echo "[warn] STREME failed for ${TF}" >&2
fi

# ---- candidates -> held-out ranking -----------------------------------------
CAND=${O}/candidates.meme
python "${M}/scripts/homer_motifs_to_meme.py" \
  --homer "${O}/homer/homerMotifs.all.motifs" --out "${O}/homer_denovo.meme"
cp "${O}/homer_denovo.meme" "${CAND}"
[[ -s "${O}/streme/streme.txt" ]] && awk '/^MOTIF/{p=1} p' "${O}/streme/streme.txt" >> "${CAND}"
python "${M}/scripts/rank_motifs_by_performance.py" --motifs "${CAND}" \
  --pos-fa "${O}/held.gc.fa" --neg-fa "${O}/bg_held.gc.fa" --out "${O}/ranked_motifs.tsv"

# ---- annotation ----------------------------------------------------------------
tomtom -no-ssc -oc "${O}/tomtom" -verbosity 1 -min-overlap 5 -dist pearson -thresh 0.1 \
  "${CAND}" "${MOTIF_DB}"
tomtom -no-ssc -oc "${O}/tomtom_artifacts" -verbosity 1 -min-overlap 5 -dist pearson -thresh 0.1 \
  "${CAND}" "${ARTIFACT_DB}"
python "${M}/scripts/flag_motif_artifacts.py" --tomtom "${O}/tomtom/tomtom.tsv" \
  --artifact-tomtom "${O}/tomtom_artifacts/tomtom.tsv" \
  --ranked "${O}/ranked_motifs.tsv" --out "${O}/ranked_annotated.tsv"
rm -rf "${TMPDIR}"
echo "[$(date)] done ${TF} -> ${O}/ranked_annotated.tsv"
