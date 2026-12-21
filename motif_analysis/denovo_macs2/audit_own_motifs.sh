#!/bin/bash
#SBATCH --job-name=dnm_audit
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#
# Own-motif audit for every panel TF that has a database motif (HOCOMOCO v12, Codebook,
# JASPAR in merged_human_motifs.meme): held-out AUROC of each own motif on the TF's
# even-chromosome sc MACS2 sites (out/sites/<TF>/held.bed, the strict set of the de novo
# run) vs the TF's GC-matched open-chromatin background, plus Alu fraction.
# Same test as diag_controls.sh (bulk CTCF = 0.72, sc CTCF = 0.47).
#   sbatch motif_analysis/denovo_macs2/audit_own_motifs.sh
set -euo pipefail
ROOT=/work/users/d/y/dyy12/XuLab
M=${ROOT}/motif_analysis
D=${M}/denovo_macs2
OUT=${OUT:-${D}/out}
A=${OUT}/audit; mkdir -p "${A}/motifs" "${A}/work"
FA=${ROOT}/downstream/cache/hg38.fa
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
export PATH=/nas/longleaf/rhel9/apps/bedtools/2.31.1/bedtools2/bin:${PATH}

# per-TF own-motif MEME files
python - "${M}/cache/motifdb/merged_human_motifs.meme" "${OUT}/sites" "${A}/motifs" <<'EOF'
import re, sys
from pathlib import Path
db, sites, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tfs = {d.name for d in sites.iterdir() if d.is_dir() and not d.name.startswith("_")}
lines = db.read_text().split("\n")
first = next(i for i, ln in enumerate(lines) if ln.startswith("MOTIF"))
hdr, blocks, cur = lines[:first], [], None
for ln in lines[first:]:
    if ln.startswith("MOTIF"):
        cur = [ln]; blocks.append(cur)
    elif cur is not None:
        cur.append(ln)
def names(motif_line):
    f = motif_line.split()
    src, mid = f[1].split("|", 1)
    if src == "jaspar":
        return {n.upper() for n in re.split(r"::", f[2] if len(f) > 2 else "")}
    return {re.split(r"[._@]", mid, 1)[0].upper()}
own = {}
for b in blocks:
    for n in names(b[0]) & tfs:
        own.setdefault(n, []).append(b)
for tf, bl in own.items():
    (out / f"{tf}.meme").write_text("\n".join(hdr + [ln for b in bl for ln in b]) + "\n")
print(f"[motifs] {len(own)}/{len(tfs)} TFs have a database motif")
EOF

even='^chr(2|4|6|8|10|12|14|16|18|20|22)\t'
[[ -s "${A}/alu.bed" ]] || awk -F'\t' '$1 ~ /\|SINE\|Alu/ {print $2"\t"$3-1"\t"$4}' \
  /nas/longleaf/rhel9/apps/homer/5.1/data/genomes/hg38/hg38.repeats | sort -k1,1 -k2,2n > "${A}/alu.bed"

TAG=${GENOME_BG:+_genome}; [[ "${GENOME_BG:-0}" == "1" ]] || TAG=""
echo -e "tf\tset\tn\talu_frac\tgc_matched_n\tmotif\tauroc\tauprc" > "${A}/audit_all${TAG}.tsv"
score() {  # tf set bed bg_bed
  local tf=$1 set=$2 bed=$3 bgbed=$4 w=${A}/work/${1}_${2}
  local n alu m
  n=$(wc -l < "${bed}")
  (( n >= 100 )) || { echo "[skip] ${tf} ${set}: ${n} sites" >&2; return 0; }
  alu=$(bedtools intersect -u -a "${bed}" -b "${A}/alu.bed" | wc -l)
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${bed}" -fo "${w}.fa"
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${bgbed}" -fo "${w}.bg.fa"
  python "${M}/scripts/gc_match_fasta.py" --fg "${w}.fa" --bg "${w}.bg.fa" \
    --out-fg "${w}.gc.fa" --out-bg "${w}.bg.gc.fa" > /dev/null
  python "${M}/scripts/rank_motifs_by_performance.py" --motifs "${A}/motifs/${tf}.meme" \
    --pos-fa "${w}.gc.fa" --neg-fa "${w}.bg.gc.fa" --out "${w}.ranked.tsv" > /dev/null
  m=$(grep -c ">" "${w}.gc.fa")
  tail -n +2 "${w}.ranked.tsv" | awk -v tf="${tf}" -v s="${set}" -v n="${n}" -v a="${alu}" -v m="${m}" \
    'BEGIN{OFS="\t"}{printf "%s\t%s\t%d\t%.3f\t%d\t%s\t%s\t%s\n", tf,s,n,a/n,m,$1,$5,$6}' >> "${A}/audit_all${TAG}.tsv"
  rm -f "${w}.fa" "${w}.bg.fa" "${w}.gc.fa" "${w}.bg.gc.fa"
}
if [[ "${GENOME_BG:-0}" == "1" ]]; then
  # random even-chr genomic windows (blacklist excluded) and the union-ATAC centres, as
  # backgrounds/reference: do sc sites beat the genome, and do they beat open chromatin itself?
  grep -P "^chr(2|4|6|8|10|12|14|16|18|20|22)\t" "${ROOT}/downstream/cache/hg38.chrom.sizes" > "${A}/work/even.genome"
  bedtools random -l 101 -n 60000 -seed 7 -g "${A}/work/even.genome" | sort -k1,1 -k2,2n \
    | bedtools intersect -v -a - -b "${ROOT}/downstream/cache/hg38-blacklist.v2.bed.gz" > "${A}/work/genome_bg.bed"
  zcat "${ROOT}/data/HEK293T_ATAC_union3.bed.gz" | grep -P "${even}" \
    | awk 'BEGIN{OFS="\t"}{c=int(($2+$3)/2); print $1,c-50,c+51,"a"NR}' | sort -k1,1 -k2,2n > "${A}/work/atac_even.bed"
fi
for mf in "${A}"/motifs/*.meme; do
  tf=$(basename "${mf}" .meme)
  echo "[$(date +%T)] ${tf}"
  if [[ "${GENOME_BG:-0}" == "1" ]]; then
    score "${tf}" sc_vs_genome "${OUT}/sites/${tf}/held.bed" "${A}/work/genome_bg.bed"
    score "${tf}" atac_vs_genome "${A}/work/atac_even.bed" "${A}/work/genome_bg.bed"
  else
    score "${tf}" sc_strict "${OUT}/sites/${tf}/held.bed" "${OUT}/sites/${tf}/bg_held.bed"
  fi
done
# bulk CTCF reference (same scoring)
grep -P "${even}" "${ROOT}/data/CTCF_majority2of3.bed" > "${A}/work/CTCF_bulk.all"
shuf -n 2000 --random-source=<(yes) "${A}/work/CTCF_bulk.all" \
  | awk 'BEGIN{OFS="\t"}{c=int(($2+$3)/2); print $1,c-50,c+51,"b"NR}' | sort -k1,1 -k2,2n > "${A}/work/CTCF_bulk.bed"
if [[ "${GENOME_BG:-0}" == "1" ]]; then
  score CTCF bulk_vs_genome "${A}/work/CTCF_bulk.bed" "${A}/work/genome_bg.bed"
else
  score CTCF bulk_ref "${A}/work/CTCF_bulk.bed" "${OUT}/sites/CTCF/bg_held.bed"
fi

# best own motif per TF
python - "${A}/audit_all${TAG}.tsv" "${A}/audit_best${TAG}.tsv" <<'EOF'
import sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])][1:]
best = {}
for r in rows:
    k = (r[0], r[1])
    if k not in best or float(r[6]) > float(best[k][6]):
        best[k] = r
with open(sys.argv[2], "w") as f:
    f.write("tf\tset\tn\talu_frac\tgc_matched_n\tbest_motif\tbest_auroc\tbest_auprc\tn_own_motifs\tsignal\n")
    for k, r in sorted(best.items(), key=lambda kv: -float(kv[1][6])):
        nm = sum(1 for x in rows if (x[0], x[1]) == k)
        a = float(r[6])
        sig = "yes" if a >= 0.6 else ("weak" if a >= 0.55 else "no")
        f.write("\t".join(r + [str(nm), sig]) + "\n")
print(open(sys.argv[2]).read())
EOF
