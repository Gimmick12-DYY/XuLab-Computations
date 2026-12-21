#!/bin/bash
#SBATCH -J ctcf_fimo
#SBATCH -p general
#SBATCH -t 12:00:00
#SBATCH -c 24
#SBATCH --mem=32g
#SBATCH -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/logs/fimo_%j.out
# Genome-wide FIMO scan of the JASPAR CTCF core motif (MA0139.2, the current
# version of MA0139.1) on hg38, p < 1e-4, background = hg38 0-order composition.
set -euo pipefail
module load meme/5.5.7 samtools
OUT=/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/motif
FA=/work/users/d/y/dyy12/XuLab/downstream/cache/hg38.fa
DB=/work/users/d/y/dyy12/XuLab/motif_analysis/cache/motifdb/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt
mkdir -p "$OUT/chrom"
meme-get-motif -id MA0139.2 "$DB" > "$OUT/MA0139.2.meme"
fasta-get-markov -m 0 "$FA" "$OUT/hg38.bg" 2> /dev/null
CHR=$(printf "chr%s " {1..22} X Y)
export OUT FA
echo $CHR | tr ' ' '\n' | xargs -P 24 -I{} bash -c '
  samtools faidx "$FA" {} > "$OUT/chrom/{}.fa"
  fimo --thresh 1e-4 --text --skip-matched-sequence --bfile "$OUT/hg38.bg" \
       "$OUT/MA0139.2.meme" "$OUT/chrom/{}.fa" 2> /dev/null \
    | awk -v OFS="\t" "NR>1{print \$3,\$4-1,\$5,\$6,\$7,\$8}" > "$OUT/chrom/{}.hits.tsv"
  rm "$OUT/chrom/{}.fa"'
cat $(for c in $CHR; do echo "$OUT/chrom/$c.hits.tsv"; done) > "$OUT/CTCF_MA0139.2_fimo_p1e-4_hg38.bed"
rm -r "$OUT/chrom"
wc -l "$OUT/CTCF_MA0139.2_fimo_p1e-4_hg38.bed"
