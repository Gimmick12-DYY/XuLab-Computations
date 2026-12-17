#!/bin/bash
#SBATCH -J k27me3m
#SBATCH -p general
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/own_top1000/logs/%x_%j.log
# m84: one tagAlign per mark from both replicates (code of m2b_abc_k27ac/k27ac_merge.sbatch), and H3K27me3 over input per ChromHMM state as a check of the signal
set -euo pipefail
O=/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/histone_variants; B=$O/h3k27me3; I=/work/users/d/y/dyy12/XuLab/regulatome/m2_abc/inputs; CHMM=/work/users/d/y/dyy12/XuLab/data/HEK293T_chromHMM18.bed.gz
source /nas/longleaf/rhel9/apps/anaconda/2024.02/etc/profile.d/conda.sh; conda activate /work/users/d/y/dyy12/envs/abc; module load samtools/1.25 bedtools
tag() { for R in $2 $3; do samtools view $B/bam/$R.q30.dedup.bam | awk -v OFS="\t" '{s = and($2, 16) ? "-" : "+"; print $3, $4 - 1, $4 - 1 + length($10), "N", 1000, s}'; done | \
  awk -v OFS="\t" 'NR==FNR{r[$1]=NR; next} ($1 in r){print r[$1], $0}' $I/chrom_sizes.tsv - | LC_ALL=C sort -k1,1n -k3,3n -S 8G -T $B/tmp | cut -f2- | bgzip -@ 2 > $1.part; mv $1.part $1; tabix -p bed $1; }
tag $B/input_hek293t_gse293622.tagAlign.gz SRR32959651 SRR32959650
for R in SRR32959653 SRR32959652 SRR32959651 SRR32959650; do
  echo "@@STATE $R"; samtools view $B/bam/$R.q30.dedup.bam | awk -v OFS="\t" 'and($2, 64){print $3, $4 - 1, $4}' | LC_ALL=C sort -k1,1 -k2,2n -S 6G -T $B/tmp > $B/tmp/$R.bed
  N=$(wc -l < $B/tmp/$R.bed); bedtools intersect -a $B/tmp/$R.bed -b <(zcat $CHMM | cut -f1-4) -wa -wb | cut -f7 | sort | uniq -c | awk -v n=$N '{printf "%s %.2f%%\n", $2, 100 * $1 / n}'; rm $B/tmp/$R.bed
done
tag $O/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz SRR32959653 SRR32959652
echo "H3K27me3 tags $(zcat $O/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz | wc -l)"; echo done
