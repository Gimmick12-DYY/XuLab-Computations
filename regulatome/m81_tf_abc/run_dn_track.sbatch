#!/bin/bash
#SBATCH -J m81dntrack
#SBATCH -p general
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/out/m81dntrack_%j.log
# m81 amendment 4: pooled HEK293T ATAC cut sites, pileup, local background, background-free tracks
set -eo pipefail
X=/work/users/d/y/dyy12/XuLab; W=$X/regulatome/m81_tf_abc/out/dn; mkdir -p $W/tmp; cd $W; B=/work/users/d/y/dyy12/conda/envs/atac/bin; export PATH=$B:$PATH TMPDIR=$W/tmp
K='$1 ~ /^chr([0-9]+|X|Y)$/'
zcat $X/regulatome/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz | awk "$K" | gzip -1 > omni.tagAlign.gz &
for g in gse152177 gse283384; do bedtools bamtobed -i $X/atac_validation/work/${g}_wt/bam/${g}_wt.pooled.bam | awk -v OFS="\t" "$K"'{if($6=="+")$2+=4; else $3-=5; if($3>$2)print $1,$2,$3,"N",1000,$6}' | gzip -1 > $g.tagAlign.gz & done; wait
for g in omni gse152177 gse283384; do echo "reads $g $(zcat $g.tagAlign.gz | wc -l)"; done
macs2 callpeak -t omni.tagAlign.gz gse152177.tagAlign.gz gse283384.tagAlign.gz -f BED -n dn -g hs -p 0.01 --shift -75 --extsize 150 --nomodel -B --SPMR --keep-dup all
macs2 bdgcmp -t dn_treat_pileup.bdg -c dn_control_lambda.bdg -m subtract -o sub.bdg
macs2 bdgcmp -t dn_treat_pileup.bdg -c dn_control_lambda.bdg -m FE -o fe.bdg
awk -v OFS="\t" '$4>0' sub.bdg > dn_sub.bdg; awk -v OFS="\t" '$4>1{print $1,$2,$3,$4-1}' fe.bdg > dn_fe.bdg
for f in dn_sub dn_fe; do bedtools merge -d 200 -i $f.bdg | awk '$3-$2>=150{n++;b+=$3-$2}END{print "'$f' runs of at least 150 bp",n,"covering Mb",b/1e6}'; done
wc -l dn_peaks.narrowPeak; rm -f sub.bdg fe.bdg *.tagAlign.gz; ls -la; echo done
