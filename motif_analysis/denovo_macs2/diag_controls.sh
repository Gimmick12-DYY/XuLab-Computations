#!/bin/bash
#SBATCH --job-name=dnm_diag
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#
# Why do the 5 controls miss their own motif? Held-out AUROC of each control's
# known database motif (and Alu overlap) on even-chromosome site sets:
#   filtered = the run's held.gc.fa (p<=1e-5, masked, shared-filtered)
#   top_logp = top 2000 raw summits by -log10 p, no filters
#   top_fc   = top 2000 raw summits by fold enrichment, no filters
#   bulk     = CTCF only: bulk CTCF majority-2-of-3 peaks (positive control for the evaluation)
# each vs the TF's open-chromatin background, GC-matched.
#   sbatch motif_analysis/denovo_macs2/diag_controls.sh
set -euo pipefail
ROOT=/work/users/d/y/dyy12/XuLab
M=${ROOT}/motif_analysis
D=${M}/denovo_macs2
OUT=${D}/out
G=${OUT}/diag; mkdir -p "${G}"
FA=${ROOT}/downstream/cache/hg38.fa
MACS=/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
export PATH=/nas/longleaf/rhel9/apps/bedtools/2.31.1/bedtools2/bin:${PATH}

# known motifs
DB=${M}/cache/motifdb/merged_human_motifs.meme
python - "${DB}" "${G}/controls.meme" <<'EOF'
import sys
want = {"h12|CTCF.H12CORE.0.P.B", "h12|NRF1.H12CORE.0.PS.A", "h12|NFYA.H12CORE.0.P.B",
        "jaspar|MA0088.2", "h12|MAZ.H12CORE.0.P.B"}
lines = open(sys.argv[1]).read().split("\n")
first = next(i for i, ln in enumerate(lines) if ln.startswith("MOTIF"))
hdr, out, keep = lines[:first], [], False
for ln in lines[first:]:
    if ln.startswith("MOTIF"):
        keep = ln.split()[1] in want
    if keep:
        out.append(ln)
open(sys.argv[2], "w").write("\n".join(hdr + out) + "\n")
EOF
grep -c "^MOTIF" "${G}/controls.meme"

# Alu intervals
awk -F'\t' '$1 ~ /\|SINE\|Alu/ {print $2"\t"$3-1"\t"$4}' \
  /nas/longleaf/rhel9/apps/homer/5.1/data/genomes/hg38/hg38.repeats | sort -k1,1 -k2,2n > "${G}/alu.bed"

even='^chr(2|4|6|8|10|12|14|16|18|20|22)\t'
mk_top() {  # narrowPeak col -> top 2000 summit windows, even chr; $4 = half-width (50)
  local f=${4:-50}
  grep -P "${even}" "$1" | sort -t$'\t' -k"$2","$2"gr > "$3.all"
  head -2000 "$3.all" | awk -v f="${f}" 'BEGIN{OFS="\t"}{s=$2+$10; print $1,s-f,s+f+1,"s"NR}' \
    | sort -k1,1 -k2,2n > "$3"
  rm "$3.all"
}
echo -e "tf\tset\tn\talu_frac\tgc_matched_n\tmotif\tauroc\tauprc" > "${G}/diag.tsv"
score() {  # tf set bed [bg_fasta]
  local tf=$1 set=$2 bed=$3 w=${G}/${1}_${2} bgfa=${4:-${OUT}/denovo/${1}/bg_held.fa}
  local n alu
  n=$(wc -l < "${bed}")
  alu=$(bedtools intersect -u -a "${bed}" -b "${G}/alu.bed" | wc -l)
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${bed}" -fo "${w}.fa"
  python "${M}/scripts/gc_match_fasta.py" --fg "${w}.fa" --bg "${bgfa}" \
    --out-fg "${w}.gc.fa" --out-bg "${w}.bg.gc.fa" > /dev/null
  python "${M}/scripts/rank_motifs_by_performance.py" --motifs "${G}/controls.meme" \
    --pos-fa "${w}.gc.fa" --neg-fa "${w}.bg.gc.fa" --out "${w}.ranked.tsv" > /dev/null
  local m; m=$(grep -c ">" "${w}.gc.fa")
  tail -n +2 "${w}.ranked.tsv" | awk -v tf="${tf}" -v s="${set}" -v n="${n}" -v a="${alu}" -v m="${m}" \
    'BEGIN{OFS="\t"}{printf "%s\t%s\t%d\t%.3f\t%d\t%s\t%s\t%s\n", tf,s,n,a/n,m,$1,$5,$6}' >> "${G}/diag.tsv"
}
for tf in CTCF NRF1 NFYA ZNF143 MAZ; do
  np=${MACS}/TF.${tf}/TF.${tf}_peaks.narrowPeak
  # filtered set: the run's held-out sites (BED, so Alu overlap can be counted)
  score "${tf}" filtered "${OUT}/sites/${tf}/held.bed"
  : "filtered done ${tf}"
  mk_top "${np}" 8 "${G}/${tf}_top_logp.bed"; score "${tf}" top_logp "${G}/${tf}_top_logp.bed"
  mk_top "${np}" 7 "${G}/${tf}_top_fc.bed";   score "${tf}" top_fc   "${G}/${tf}_top_fc.bed"
  if [[ "${WIDE:-0}" == "1" ]]; then
    awk 'BEGIN{OFS="\t"}{c=$2+50; print $1,c-250,c+251,$4}' "${OUT}/sites/${tf}/bg_held.bed" > "${G}/${tf}_bg_w250.bed"
    bedtools getfasta -nameOnly -fi "${FA}" -bed "${G}/${tf}_bg_w250.bed" -fo "${G}/${tf}_bg_w250.fa"
    mk_top "${np}" 8 "${G}/${tf}_top_logp_w250.bed" 250
    score "${tf}" top_logp_w250 "${G}/${tf}_top_logp_w250.bed" "${G}/${tf}_bg_w250.fa"
  fi
done
grep -P "${even}" "${ROOT}/data/CTCF_majority2of3.bed" > "${G}/CTCF_bulk.all"
shuf -n 2000 --random-source=<(yes) "${G}/CTCF_bulk.all" \
  | awk 'BEGIN{OFS="\t"}{c=int(($2+$3)/2); print $1,c-50,c+51,"b"NR}' | sort -k1,1 -k2,2n > "${G}/CTCF_bulk.bed"
score CTCF bulk "${G}/CTCF_bulk.bed"
column -t "${G}/diag.tsv"
