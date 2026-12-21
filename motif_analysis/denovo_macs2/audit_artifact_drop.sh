#!/bin/bash
#SBATCH --job-name=dnm_artdrop
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#
# Own-motif audit after dropping Codebook-style artifacts from the lab MACS2 sites.
# Sites dropped (foreground AND background, so the comparison stays fair):
#   - overlap with an Alu (RepeatMasker via HOMER hg38.repeats)
#   - a FIMO hit (p < ART_P, default 1e-5) to a Codebook artifact motif from the
#     non-endogenous categories: self-annealing ACGACG, GGAGGG, Alu-fragment, CAC-repeat,
#     GGAA-repeat, GACA/GAC (the NFI / SP-KLF / ETS / NR "endogenous TF" categories are
#     real HEK293 TF motifs, so they are not used to drop sites)
# Then held-out AUROC of each TF's own database motif vs open chromatin and vs genome.
# Inputs: out/sites/<TF>/{held,bg_held}.bed (lab MACS2, p<=1e-5, strict), out/audit/.
#   sbatch motif_analysis/denovo_macs2/audit_artifact_drop.sh
set -euo pipefail
ROOT=/work/users/d/y/dyy12/XuLab
M=${ROOT}/motif_analysis
D=${M}/denovo_macs2
OUT=${OUT:-${D}/out}
A=${OUT}/audit
W=${A}/artdrop; mkdir -p "${W}"
FA=${ROOT}/downstream/cache/hg38.fa
ART_P=${ART_P:-1e-5}
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate data_prep
export PATH=/nas/longleaf/rhel9/apps/bedtools/2.31.1/bedtools2/bin:/nas/longleaf/rhel9/apps/meme/5.5.7/bin:${PATH}

# non-endogenous Codebook artifact motifs
python - "${M}/cache/motifdb/codebook_artifacts.meme" "${W}/artifacts_drop.meme" <<'EOF'
import re, sys
lines = open(sys.argv[1]).read().split("\n")
first = next(i for i, ln in enumerate(lines) if ln.startswith("MOTIF"))
endog = re.compile(r"endogenous", re.I)
out, keep, n = lines[:first], False, 0
for ln in lines[first:]:
    if ln.startswith("MOTIF"):
        keep = not endog.search(ln)
        n += keep
    if keep:
        out.append(ln)
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print(f"[artifacts] {n} non-endogenous artifact motifs")
EOF

# drop Alu overlap + artifact-motif hits from a named BED -> filtered BED; prints kept/total
drop() {  # in_bed out_bed
  local in=$1 out=$2 tmp=${2%.bed}
  bedtools intersect -v -a "${in}" -b "${A}/alu.bed" > "${tmp}.noalu.bed"
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${tmp}.noalu.bed" -fo "${tmp}.fa"
  fimo --text --thresh "${ART_P}" --verbosity 1 "${W}/artifacts_drop.meme" "${tmp}.fa" \
    | awk 'NR>1{print $3}' | sort -u > "${tmp}.hits"
  awk 'NR==FNR{h[$1]; next} !($4 in h)' "${tmp}.hits" "${tmp}.noalu.bed" > "${out}"
  echo -e "$(basename "${in}")\t$(wc -l < "${in}")\t$(wc -l < "${tmp}.noalu.bed")\t$(wc -l < "${out}")" >> "${W}/drop_counts.tsv"
  rm -f "${tmp}.noalu.bed" "${tmp}.fa" "${tmp}.hits"
}

echo -e "tf\tset\tn\talu_frac\tgc_matched_n\tmotif\tauroc\tauprc" > "${W}/audit_all.tsv"
echo -e "bed\tn_in\tn_no_alu\tn_no_alu_no_artifact" > "${W}/drop_counts.tsv"
score() {  # tf set bed bg_bed
  local tf=$1 set=$2 bed=$3 bgbed=$4 w=${W}/${1}_${2}
  local n m
  n=$(wc -l < "${bed}")
  (( n >= 100 )) || { echo "[skip] ${tf} ${set}: ${n} sites" >&2; return 0; }
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${bed}" -fo "${w}.fa"
  bedtools getfasta -nameOnly -fi "${FA}" -bed "${bgbed}" -fo "${w}.bg.fa"
  python "${M}/scripts/gc_match_fasta.py" --fg "${w}.fa" --bg "${w}.bg.fa" \
    --out-fg "${w}.gc.fa" --out-bg "${w}.bg.gc.fa" > /dev/null
  python "${M}/scripts/rank_motifs_by_performance.py" --motifs "${A}/motifs/${tf}.meme" \
    --pos-fa "${w}.gc.fa" --neg-fa "${w}.bg.gc.fa" --out "${w}.ranked.tsv" > /dev/null
  m=$(grep -c ">" "${w}.gc.fa")
  tail -n +2 "${w}.ranked.tsv" | awk -v tf="${tf}" -v s="${set}" -v n="${n}" -v m="${m}" \
    'BEGIN{OFS="\t"}{printf "%s\t%s\t%d\t0\t%d\t%s\t%s\t%s\n", tf,s,n,m,$1,$5,$6}' >> "${W}/audit_all.tsv"
  rm -f "${w}.fa" "${w}.bg.fa" "${w}.gc.fa" "${w}.bg.gc.fa"
}

drop "${A}/work/genome_bg.bed" "${W}/genome_bg.drop.bed"
for mf in "${A}"/motifs/*.meme; do
  tf=$(basename "${mf}" .meme)
  echo "[$(date +%T)] ${tf}"
  drop "${OUT}/sites/${tf}/held.bed" "${W}/${tf}_held.drop.bed"
  drop "${OUT}/sites/${tf}/bg_held.bed" "${W}/${tf}_bg_held.drop.bed"
  score "${tf}" drop_vs_ocr    "${W}/${tf}_held.drop.bed" "${W}/${tf}_bg_held.drop.bed"
  score "${tf}" drop_vs_genome "${W}/${tf}_held.drop.bed" "${W}/genome_bg.drop.bed"
done
drop "${A}/work/CTCF_bulk.bed" "${W}/CTCF_bulk.drop.bed"
score CTCF bulk_drop_vs_ocr    "${W}/CTCF_bulk.drop.bed" "${W}/CTCF_bg_held.drop.bed"
score CTCF bulk_drop_vs_genome "${W}/CTCF_bulk.drop.bed" "${W}/genome_bg.drop.bed"

python - "${W}/audit_all.tsv" "${W}/audit_best.tsv" <<'EOF'
import sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])][1:]
best = {}
for r in rows:
    k = (r[0], r[1])
    if k not in best or float(r[6]) > float(best[k][6]):
        best[k] = r
tfs = sorted({k[0] for k in best})
sets = sorted({k[1] for k in best})
with open(sys.argv[2], "w") as f:
    f.write("tf\t" + "\t".join(f"{s}_auroc\t{s}_n" for s in sets) + "\tbest_motif\n")
    for tf in sorted(tfs, key=lambda t: -float(best.get((t, "drop_vs_genome"), [0]*7)[6])):
        cells = []
        for s in sets:
            r = best.get((tf, s))
            cells += [r[6], r[2]] if r else ["", ""]
        bm = (best.get((tf, "drop_vs_genome")) or best.get((tf, sets[0])) or [""] * 6)[5]
        f.write(tf + "\t" + "\t".join(cells) + f"\t{bm}\n")
print(open(sys.argv[2]).read())
EOF
