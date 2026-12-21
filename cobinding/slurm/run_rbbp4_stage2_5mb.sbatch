#!/bin/bash
#SBATCH --job-name=rbbp4_st2_5mb
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_st2_5mb-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_st2_5mb-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --mail-type=FAIL
#
# RBBP4 second Cicero step: long-range search among the regions already in the
# 1 Mb Our Run pairs (k=50 / cap 10k / seed 555; 20,613 selected pairs).
#   1. regions = every peak in those pairs
#   2. Cicero again on the peak matrix restricted to those regions, 5 Mb window,
#      same k / cap / seed, same RBBP4 shuffle null (p <= 0.05)
#   3. new long-range pairs = round-2 pairs spanning > 1 Mb
#   4. combined = 1 Mb pairs + long-range pairs; cliques on combined and on
#      long-range alone; loop metrics with a 10,000-draw same-chromosome null
# Peakachu loops span at most 3 Mb, so pairs longer than that cannot match a loop.
#
#   sbatch cobinding/slurm/run_rbbp4_stage2_5mb.sbatch

set -euo pipefail

XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
CICERO_ROOT="${COB}/cicero"
SRC_MM="${COB}/work/RBBP4_labpmat/cicero/mm"
ONE_MB_EDGES="${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"
PERM_PARA="/vast/som/xujie_lab/TAGATG-293T/combined/Cell1000/cicero/RBBP4.perm.fitConns.para.txt"
SEL="${XULAB}/data/TF.RBBP4.fitConns.res.sel"
CHROMHMM="${XULAB}/data/HEK293T_chromHMM18.bed.gz"
PY_ENV="/work/users/d/y/dyy12/conda/envs/cobinding"
CICERO_ENV="${CICERO_ENV:-cicero}"
N_PERM="${N_PERM:-10000}"
MIN_SPAN="${MIN_SPAN:-1000000}"

TAG="RBBP4_sweep_k50_i10000_s555_stage2_w5mb"
WORK="${COB}/work/${TAG}"
RESULTS="${COB}/results/${TAG}"
CFG="${WORK}/config.yaml"
mkdir -p "${WORK}/cicero/mm" "${RESULTS}" "${WORK}/tmp" "${COB}/logs"
export TMPDIR="${WORK}/tmp"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${PY_ENV}"

# ---- 1. regions from the 1 Mb Our Run pairs ----------------------------------
python "${COB}/scripts/extract_pairs_peaks.py" \
  --edges "${ONE_MB_EDGES}" --qval 1 --out "${WORK}/stage1_peaks.txt"

# ---- 2. restricted peak matrix (rows = those regions) -------------------------
python - "${SRC_MM}" "${WORK}/stage1_peaks.txt" "${WORK}/cicero/mm" <<'PY'
import gzip, shutil, sys
from pathlib import Path
import scipy.io as sio
src, keep_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
regions = [l.strip() for l in gzip.open(src / "regions.tsv.gz", "rt") if l.strip()]
keep = {l.strip() for l in open(keep_path) if l.strip()}
def norm(r):
    return r.replace("_", ":", 1).replace("_", "-", 1) if r.count("_") == 2 else r
idx = [i for i, r in enumerate(regions) if norm(r) in keep or r in keep]
M = sio.mmread(gzip.open(src / "matrix.mtx.gz")).tocsr()
by_row = M.shape[0] == len(regions)
M = M[idx] if by_row else M.T.tocsr()[idx].T
with gzip.open(out / "matrix.mtx.gz", "wb") as fh:
    sio.mmwrite(fh, M.tocoo())
with gzip.open(out / "regions.tsv.gz", "wt") as fh:
    fh.write("\n".join(regions[i] for i in idx) + "\n")
shutil.copy(src / "barcodes.tsv.gz", out / "barcodes.tsv.gz")
print(f"regions kept {len(idx)} of {len(regions)} (wanted {len(keep)}); matrix {M.shape}; rows_are_regions={by_row}")
if len(idx) < 0.95 * len(keep):
    sys.exit("too few regions matched; check region name format")
PY

cat > "${CFG}" <<EOF
paths:
  work_dir: ${WORK}/cicero
cicero:
  min_cells_per_peak: 1
  num_dim: 50
  k_metacell: 50
  metacell_max_iter: 10000
  window_bp: 5000000
  sample_num: 100
  max_cells: 0
  random_seed: 555
  shuffle: none
EOF

# ---- 3. Cicero round 2 at 5 Mb ------------------------------------------------
conda activate "${CICERO_ENV}"
module unload r 2>/dev/null || true
cd "${CICERO_ROOT}"
Rscript scripts/02_build_cds.R  --config "${CFG}" --work-dir "${WORK}/cicero"
Rscript scripts/03_run_cicero.R --config "${CFG}" --work-dir "${WORK}/cicero"
CONNS="${WORK}/cicero/cicero/coaccess.tsv.gz"

conda activate "${PY_ENV}"
cd "${XULAB}"
python "${COB}/scripts/cicero_conns_to_edges.py" \
  --tf RBBP4 --conns "${CONNS}" --out-dir "${WORK}" \
  --chromhmm "${CHROMHMM}" --max-dist 5000000 \
  --coaccess-min -1 --max-p 0.05 \
  --pval-method shuffle --shuffle-para "${PERM_PARA}" \
  --sel "${SEL}"

# ---- 4. long-range pairs and the combined set ---------------------------------
python - "${WORK}/RBBP4.peak_edges.tsv" "${ONE_MB_EDGES}" "${WORK}" "${MIN_SPAN}" <<'PY'
import sys
from pathlib import Path
two, one, work, min_span = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])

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
i1, i2 = cols.index("peak1"), cols.index("peak2")
long_rows, n_short = [], 0
for l in r2:
    p = l.rstrip("\n").split("\t")
    (c1, m1), (c2, m2) = mid(p[i1]), mid(p[i2])
    if c1 == c2 and abs(m2 - m1) > min_span:
        long_rows.append(l)
    else:
        n_short += 1
(work / "RBBP4.peak_edges.long.tsv").write_text(h2 + "".join(long_rows))
if h1.rstrip("\n").split("\t") != cols:
    sys.exit("1 Mb and round-2 edge files have different columns")
(work / "RBBP4.peak_edges.combined.tsv").write_text(h1 + "".join(r1) + "".join(long_rows))
spans = sorted(abs(mid(l.split("\t")[i2])[1] - mid(l.split("\t")[i1])[1]) for l in long_rows)
print(f"round-2 selected pairs {len(r2)}; <= {min_span} bp {n_short}; long-range {len(long_rows)}")
if spans:
    print(f"long-range span median {spans[len(spans)//2]:,} max {spans[-1]:,}; <=3 Mb {sum(s <= 3_000_000 for s in spans)}")
print(f"combined pairs {len(r1) + len(long_rows)}")
PY

for SET in long combined; do
  python "${COB}/scripts/cluster_peaks.py" \
    --edges "${WORK}/RBBP4.peak_edges.${SET}.tsv" --out-dir "${RESULTS}/${SET}" \
    --qval 0.05 --coaccess-min 0 --min-support 1 \
    --min-clique 3 --share 2 --net-min-comp 3 --net-big 10 \
    --max-dist 5000000 || echo "cluster_peaks failed for ${SET}"
  echo "== ${SET}"; cat "${RESULTS}/${SET}/summary.txt" 2>/dev/null || true
done

# ---- 5. loop metrics + 10,000-draw permutation --------------------------------
ARGS=()
for SET in combined long; do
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
