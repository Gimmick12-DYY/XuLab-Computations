#!/bin/bash
#SBATCH -J r17dl -p general -t 8:00:00 --mem=8g -c 1 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r17dl_%j.log
# ENCODE input controls for round 17 log2(ChIP/input) tracks (user approved 2026-12-07 16:39Z):
# CTCF control ENCSR000DTV (ENCFF846BEG, ENCFF064SFP); HEK293 GFP control ENCSR598OXI (ENCFF757KLZ).
set -uo pipefail
D=/work/users/d/y/dyy12/XuLab/data/chip_inputs; mkdir -p $D; cd $D
while read acc md5; do
  for try in 1 2 3 4 5 6; do
    curl -sSL -C - --retry 5 -o $acc.bam "https://www.encodeproject.org/files/$acc/@@download/$acc.bam"
    got=$(md5sum $acc.bam | cut -d' ' -f1)
    [ "$got" = "$md5" ] && { echo "$acc md5 OK"; break; }
    echo "$acc md5 mismatch ($got), try $try"; [ $try -ge 3 ] && rm -f $acc.bam; sleep 30
  done
done <<LIST
ENCFF846BEG 8027810c3a02ee43481f3b132dff083b
ENCFF064SFP 28a006fb188ccdd57520bc7df575a483
ENCFF757KLZ 46805f3e97508775c87cfbae5ea651b2
LIST
module load samtools/1.21
for f in ENCFF846BEG ENCFF064SFP ENCFF757KLZ; do [ -f $f.bam.bai ] || samtools index $f.bam; done
ls -la
