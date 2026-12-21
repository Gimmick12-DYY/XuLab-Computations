#!/bin/bash
#SBATCH --job-name=rbbp4_st2_null
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_st2_null-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_st2_null-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL
#
# Distance-banded shuffle null for the RBBP4 5 Mb second Cicero step.
# 1. Same restricted 5 Mb Cicero (same CDS, k/cap/seed) on peak-permuted counts
#    (--shuffle perm: each peak keeps its accessibility profile, position is shuffled).
# 2. Fit a Gaussian null per distance band, refilter the real round-2 pairs (p <= 0.05).
# 3. Cliques on the new combined set, then the slide-16 loop table (observed only)
#    on the old 0.5 loops and the wild-type 0.9 / 0.7 loops.
# Reads the existing stage2_w5mb run; writes only to *_stage2_w5mb_bandnull folders.
set -euo pipefail
XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
SRC="${COB}/work/RBBP4_sweep_k50_i10000_s555_stage2_w5mb"
TAG="RBBP4_sweep_k50_i10000_s555_stage2_w5mb_bandnull"
WORK="${COB}/work/${TAG}"
RESULTS="${COB}/results/${TAG}"
ONE_MB_EDGES="${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"
mkdir -p "${WORK}/cicero" "${RESULTS}" "${WORK}/tmp"
export TMPDIR="${WORK}/tmp"
ln -sfn "${SRC}/cicero/cds" "${WORK}/cicero/cds"
sed "s#${SRC}/cicero#${WORK}/cicero#; s#shuffle: none#shuffle: perm#" "${SRC}/config.yaml" > "${WORK}/config.yaml"
cat "${WORK}/config.yaml"
source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ ! -s "${WORK}/cicero/cicero_shuf/coaccess.tsv.gz" ]]; then
  conda activate cicero
  module unload r 2>/dev/null || true
  cd "${COB}/cicero"
  Rscript scripts/03_run_cicero.R --config "${WORK}/config.yaml" --work-dir "${WORK}/cicero" --shuffle perm
fi

conda activate "${XULAB%/XuLab}/conda/envs/cobinding"
cd "${XULAB}"
python "${COB}/scripts/refilter_long_pairs_banded_null.py" \
  --real "${SRC}/cicero/cicero/coaccess.tsv.gz" \
  --shuf "${WORK}/cicero/cicero_shuf/coaccess.tsv.gz" \
  --round2-edges "${SRC}/RBBP4.peak_edges.tsv" \
  --one-mb-edges "${ONE_MB_EDGES}" \
  --out-dir "${WORK}"

for SET in long combined; do
  python "${COB}/scripts/cluster_peaks.py" \
    --edges "${WORK}/RBBP4.peak_edges.${SET}.tsv" --out-dir "${RESULTS}/${SET}" \
    --qval 0.05 --coaccess-min 0 --min-support 1 \
    --min-clique 3 --share 2 --net-min-comp 3 --net-big 10 \
    --max-dist 5000000 || echo "cluster_peaks failed for ${SET}"
  echo "== ${SET}"; cat "${RESULTS}/${SET}/summary.txt" 2>/dev/null || true
done

[[ -s "${RESULTS}/combined/cliques.tsv" ]] || { echo "no combined cliques"; exit 1; }
SET_ARGS=(--label combined5mb_bandnull --edges "${WORK}/RBBP4.peak_edges.combined.tsv" --cliques "${RESULTS}/combined/cliques.tsv")
for L in "old_0.5 ${XULAB}/hic/work/loops 0.5" "wt_0.9 ${XULAB}/hic/work_wt293t/loops 0.9" "wt_0.7 ${XULAB}/hic/work_wt293t/loops 0.7"; do
  read -r NAME DIR CUT <<< "${L}"
  echo "######## loops ${NAME}"
  python "${XULAB}/hic/scripts/fill_slide_loop_table_loops.py" \
    --fine "${DIR}/peakachu_5000.loops.${CUT}.bedpe" --coarse "${DIR}/peakachu_10000.loops.${CUT}.bedpe" \
    --n-perm 0 "${SET_ARGS[@]}" --out-dir "${RESULTS}/slide_table_${NAME}_pad30kb"
done
echo "[$(date)] done ${TAG}"
