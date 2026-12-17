#!/bin/bash
#SBATCH -J k27me3
#SBATCH -p general
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --array=0-3
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/own_top1000/logs/%x_%A_%a.log
# m84 (SPEC.md, "Binding x histone marks"): GSE293622 HEK293T wild type, H3K27me3 rep 1, rep 2 and their inputs; same processing as m2b_abc_k27ac (bowtie2 hg38, proper pairs, MAPQ 30, duplicates removed)
set -euo pipefail
RUNS=(SRR32959653 SRR32959652 SRR32959651 SRR32959650); R=${RUNS[$SLURM_ARRAY_TASK_ID]}
B=/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/histone_variants/h3k27me3; IDX=/work/users/d/y/dyy12/XuLab/atac_validation/ref/hg38
mkdir -p $B/sra $B/fastq $B/bam $B/tmp; cd $B
module load sratoolkit/3.2.1 samtools/1.25
prefetch --max-size 20G -O $B/sra $R; vdb-validate $B/sra/$R
fasterq-dump -e 8 -t $B/tmp -O $B/fastq --split-files $B/sra/$R
echo "pairs $(($(wc -l < $B/fastq/${R}_1.fastq) / 4))"
source /nas/longleaf/rhel9/apps/anaconda/2024.02/etc/profile.d/conda.sh; conda activate /work/users/d/y/dyy12/conda/envs/atac
bowtie2 -p 8 -X 2000 --no-mixed --no-discordant -x $IDX -1 fastq/${R}_1.fastq -2 fastq/${R}_2.fastq 2> bam/$R.bowtie2.log | \
  samtools view -u -f 2 -F 1804 -q 30 - | samtools sort -n -u -@ 4 -m 1G -T $B/tmp/$R.n - | samtools fixmate -m -u - - | \
  samtools sort -@ 4 -m 1G -T $B/tmp/$R.c -u - | samtools markdup -r -s -f bam/$R.markdup.txt -@ 4 - bam/$R.q30.dedup.bam
samtools index bam/$R.q30.dedup.bam; samtools flagstat bam/$R.q30.dedup.bam > bam/$R.flagstat
cat bam/$R.bowtie2.log bam/$R.markdup.txt bam/$R.flagstat; rm -f fastq/${R}_1.fastq fastq/${R}_2.fastq
