#!/bin/bash
#SBATCH --job-name=rbbp4_w2mb_long
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_w2mb_long-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_w2mb_long-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-type=FAIL
#
# Second step from the existing 2 Mb window run (no new Cicero): take its pairs
# spanning > 1 Mb and score them against Hi-C loops, for comparison with the
# 5 Mb second step (run_rbbp4_stage2_5mb.sbatch).
#   long_regions = 2 Mb-run pairs > 1 Mb with both peaks in the 1 Mb pairs' peaks
#   long_all     = every 2 Mb-run pair > 1 Mb
#   combined     = 1 Mb pairs + long_regions
# Same clustering and loop metrics (+-30 kb, score >= 0.5) as the 5 Mb step.
#
#   sbatch cobinding/slurm/run_rbbp4_w2mb_long.sbatch

set -euo pipefail

XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
PY_ENV="/work/users/d/y/dyy12/conda/envs/cobinding"
N_PERM="${N_PERM:-10000}"
MIN_SPAN="${MIN_SPAN:-1000000}"
ONE_MB_EDGES="${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"
TWO_MB_EDGES="${COB}/work/RBBP4_sweep_k50_i10000_s555_w2mb/RBBP4.peak_edges.tsv"
STAGE1_PEAKS="${COB}/work/RBBP4_sweep_k50_i10000_s555_stage2_w5mb/stage1_peaks.txt"

TAG="RBBP4_sweep_k50_i10000_s555_w2mb_long"
WORK="${COB}/work/${TAG}"
RESULTS="${COB}/results/${TAG}"
mkdir -p "${WORK}" "${RESULTS}" "${COB}/logs"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${PY_ENV}"
cd "${XULAB}"

python - "${TWO_MB_EDGES}" "${ONE_MB_EDGES}" "${STAGE1_PEAKS}" "${WORK}" "${MIN_SPAN}" <<'PY'
import sys
from pathlib import Path
two, one, peaks, work, min_span = (Path(sys.argv[1]), Path(sys.argv[2]),
                                   Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
keep = {l.strip() for l in peaks.open() if l.strip()}

def mid(p):
    c, se = p.split(":")
    s, e = se.split("-")
    return c, (int(s) + int(e)) // 2

def read(path):
    with path.open() as f:
        header = f.readline()
        rows = [l if l.endswith("\n") else l + "\n" for l in f if l.strip()]
    return header, rows

h2, r2 = read(two)
h1, r1 = read(one)
cols = h2.rstrip("\n").split("\t")
if h1.rstrip("\n").split("\t") != cols:
    sys.exit("1 Mb and 2 Mb edge files have different columns")
i1, i2 = cols.index("peak1"), cols.index("peak2")
long_all, long_reg, spans = [], [], []
for l in r2:
    p = l.rstrip("\n").split("\t")
    (c1, m1), (c2, m2) = mid(p[i1]), mid(p[i2])
    if c1 == c2 and abs(m2 - m1) > min_span:
        long_all.append(l)
        if p[i1] in keep and p[i2] in keep:
            long_reg.append(l)
            spans.append(abs(m2 - m1))
(work / "RBBP4.peak_edges.long_all.tsv").write_text(h2 + "".join(long_all))
(work / "RBBP4.peak_edges.long_regions.tsv").write_text(h2 + "".join(long_reg))
(work / "RBBP4.peak_edges.combined.tsv").write_text(h1 + "".join(r1) + "".join(long_reg))
spans.sort()
print(f"2 Mb-run pairs {len(r2)}; > {min_span} bp {len(long_all)}; both peaks in 1 Mb pairs {len(long_reg)}")
if spans:
    print(f"long_regions span median {spans[len(spans)//2]:,} max {spans[-1]:,}")
print(f"combined pairs {len(r1) + len(long_reg)}")
PY

for SET in long_regions long_all combined; do
  python "${COB}/scripts/cluster_peaks.py" \
    --edges "${WORK}/RBBP4.peak_edges.${SET}.tsv" --out-dir "${RESULTS}/${SET}" \
    --qval 0.05 --coaccess-min 0 --min-support 1 \
    --min-clique 3 --share 2 --net-min-comp 3 --net-big 10 \
    --max-dist 5000000 || echo "cluster_peaks failed for ${SET}"
  echo "== ${SET}"; cat "${RESULTS}/${SET}/summary.txt" 2>/dev/null || true
done

ARGS=()
for SET in combined long_regions long_all; do
  if [[ -s "${RESULTS}/${SET}/cliques.tsv" ]]; then
    ARGS+=(--label "${SET}" --edges "${WORK}/RBBP4.peak_edges.${SET}.tsv" --cliques "${RESULTS}/${SET}/cliques.tsv")
  fi
done
if (( ${#ARGS[@]} )); then
  python "${XULAB}/hic/scripts/fill_slide_loop_table.py" \
    --n-perm "${N_PERM}" --seed 1 "${ARGS[@]}" \
    --out-dir "${RESULTS}/slide_perm${N_PERM}"
fi
echo "[$(date)] done ${TAG}"
