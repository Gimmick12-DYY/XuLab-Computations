#!/bin/bash
#SBATCH --job-name=rbbp4_seedx
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_seedx-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_seedx-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL
#
# Seed control for the window second search: keep 1 Mb Our Run pairs (seed 555) that the
# 1 Mb seed-2020 sweep run also selected, cluster them exactly as the window runs do, then
# score loops with the same-chromosome permutation. If this boosts the loop rate as much as
# the 2 Mb / 5 Mb intersections, the gain is reproducibility, not window size.

set -euo pipefail

XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
PY_ENV="/work/users/d/y/dyy12/conda/envs/cobinding"
N_PERM="${N_PERM:-10000}"
ONE="${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"
TWO="${COB}/work/RBBP4_sweep_k50_i10000_s2020/RBBP4.peak_edges.tsv"
TAG="RBBP4_sweep_k50_i10000_s555_x_s2020"
WORK="${COB}/work/${TAG}"
RESULTS="${COB}/results/${TAG}"
mkdir -p "${WORK}" "${RESULTS}" "${COB}/logs"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${PY_ENV}"

python - "${ONE}" "${TWO}" "${WORK}/RBBP4.peak_edges.both_windows.tsv" <<'PY'
import sys
from pathlib import Path
one, two, out = map(Path, sys.argv[1:4])

def key(a, b):
    return tuple(sorted((a, b)))

with two.open() as f:
    cols = f.readline().rstrip("\n").split("\t")
    i1, i2 = cols.index("peak1"), cols.index("peak2")
    two_keys = {key(*(lambda p: (p[i1], p[i2]))(ln.rstrip("\n").split("\t"))) for ln in f}
n_one = n_keep = 0
with one.open() as f, out.open("w") as o:
    header = f.readline()
    o.write(header)
    cols = header.rstrip("\n").split("\t")
    i1, i2 = cols.index("peak1"), cols.index("peak2")
    for line in f:
        n_one += 1
        p = line.rstrip("\n").split("\t")
        if key(p[i1], p[i2]) in two_keys:
            o.write(line if line.endswith("\n") else line + "\n")
            n_keep += 1
print(f"seed555 selected {n_one}")
print(f"seed2020 selected {len(two_keys)}")
print(f"in both {n_keep}")
PY

cd "${XULAB}"
python "${COB}/scripts/cluster_peaks.py" \
  --edges "${WORK}/RBBP4.peak_edges.both_windows.tsv" --out-dir "${RESULTS}" \
  --qval 0.05 --coaccess-min 0 --min-support 1 \
  --min-clique 3 --share 2 --net-min-comp 3 --net-big 10 \
  --max-dist 1000000
cat "${RESULTS}/summary.txt"

python "${XULAB}/hic/scripts/fill_slide_loop_table.py" \
  --n-perm "${N_PERM}" --seed 1 \
  --label both_seeds --edges "${WORK}/RBBP4.peak_edges.both_windows.tsv" --cliques "${RESULTS}/cliques.tsv" \
  --out-dir "${RESULTS}/slide_perm${N_PERM}"
echo "[$(date)] done"
