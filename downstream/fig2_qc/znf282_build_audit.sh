#!/bin/bash
# Genome build audit of every ZNF282 / ZNF79 ChIP file used for Fig 2 (hg19 vs hg38), from coordinates, not labels.
cd /work/users/d/y/dyy12/XuLab; W=results_293T_analysis/fig2_qc/build_audit; mkdir -p $W; CH=downstream/cache/hg19ToHg38.over.chain.gz
echo "== BAMs: chr1 / chr2 / chr19 length (hg38 248956422 242193529 58617616; hg19 249250621 243199373 59128983), aligner line"
for b in data/ZNF282_HEK293.bam data/chip_reps/ZNF282_SRR5197098.markdup.bam data/chip_reps/ZNF282_SRR5197099.markdup.bam data/MAZ_HEK293.bam data/ZBTB7A_HEK293.bam data/ZIC2_HEK293.bam data/ZNF777_HEK293.bam data/ENCFF139DCW.bam; do
  echo "$b $(samtools view -H $b | awk '$1=="@SQ"&&($2=="SN:chr1"||$2=="SN:chr2"||$2=="SN:chr19"){sub("LN:","",$3);printf "%s=%s ",substr($2,4),$3}') | $(samtools view -H $b | grep -E '^@PG' | grep -oE '(bwa|bowtie2|bowtie)[^\t]* .*(hg[0-9]+|GRCh[0-9]+)[^ \t]*' | head -1 | cut -c1-200)"; done
samtools view -H data/ZNF282_HEK293.bam | awk '$1=="@SQ"{sub("SN:","",$2);sub("LN:","",$3);print $2"\t"$3}' > $W/bam.sizes
ATAC=$(python3 - <<'P'
import re
s=open('downstream/fig2_qc/fig2_common.py').read(); print(re.search(r'ATAC_UNION *= *(.*)',s).group(1))
P
); echo "ATAC def: $ATAC"; AT=$(cd downstream/fig2_qc && ~/.conda/envs/cistopic/bin/python -c "from fig2_common import ATAC_UNION; print(ATAC_UNION)")
echo "== peak files: n, past hg38 chrom ends, % in HEK293T ATAC (hg38) as is, % in ATAC after hg19->hg38 liftOver, % overlapping the ZNF282 hg38 re-call top 5,000"
P0=data/ZNF282_HEK293_peaks.bed; head -2 $P0
sort -k5,5gr $P0 | head -5000 | cut -f1-3 > $W/top.bed
LO=$(command -v liftOver); [ -x "$LO" ] || { echo "liftOver not on PATH (module load ucsctools)"; exit 1; }
chk(){ f=$1; z=cat; [[ $f == *.gz ]] && z=zcat; $z $f | grep -vE '^(track|#|browser)' | awk 'BEGIN{OFS="\t"}$2~/^[0-9]+$/{c=$1; if(c!~/^chr/)c="chr"c; print c,$2,$3}' > $W/x.bed; n=$(wc -l < $W/x.bed); [ $n -eq 0 ] && { echo "$f EMPTY"; return; }
 o=$(awk 'NR==FNR{l[$1]=$2;next}($1 in l)&&$3>l[$1]' $W/bam.sizes $W/x.bed | wc -l); a=$(bedtools intersect -u -a $W/x.bed -b $AT | wc -l); t=$(bedtools intersect -u -a $W/x.bed -b $W/top.bed | wc -l)
 $LO $W/x.bed $CH $W/y.bed $W/u.bed 2>/dev/null; m=$(wc -l < $W/y.bed); b=$(bedtools intersect -u -a $W/y.bed -b $AT | wc -l); s=$(bedtools intersect -u -a $W/y.bed -b $W/top.bed | wc -l)
 awk -v f="$f" -v n=$n -v o=$o -v a=$a -v b=$b -v t=$t -v s=$s -v m=$m 'BEGIN{printf "%-95s n %7d overflow %4d | ATAC as is %5.1f lifted %5.1f | ZNF282 top as is %5.1f lifted %5.1f\n",f,n,o,100*a/n,100*b/(m>0?m:1),100*t/n,100*s/(m>0?m:1)}'; }
for f in $P0 data/ZNF282_HEK293_peaks.liftOver.bed data/geo_znf282/GSM2466515*.bed.gz data/geo_znf282/ZNF282_peaks_hg19.bed data/geo_znf282/ZNF282_peaks_hg38.bed data/benchmark_alternatives/geo/ZNF282/*.bed.gz data/benchmark_alternatives/geo/ZNF79/*.bed.gz $(find results_293T_analysis downstream -iname "*ZNF282*filtered*" -o -iname "*ZNF282*idr*" -o -iname "znf79_hg*.bed" 2>/dev/null | grep -vE "png|pdf|_unmapped") data/MAZ_HEK293_peaks.bed data/ZBTB7A_HEK293_peaks.bed data/ZIC2_HEK293_peaks.bed data/ZNF777_HEK293_peaks.bed downstream/tracks/ctcf_bulk_sources/1_ENCODE_HEK293_ENCFF314ZAL_peaks.bed data/CTCF_HEK293T_GSE103651_peaks.bed $(ls results_293T_analysis/fig2_qc/round13/r23_peaks/*.bed results_293T_analysis/fig2_qc/round13/r23_peaks/*.narrowPeak 2>/dev/null | grep -v znf79); do [ -s $f ] && chk $f; done
echo "== region tables"; for f in results_293T_analysis/fig2_qc/round11_chipdeseq2/regions.tsv results_293T_analysis/fig2_qc/round13/r24/regions.tsv; do ~/.conda/envs/cistopic/bin/python - $f <<'P'
import sys,pandas as pd
d=pd.read_csv(sys.argv[1],sep="\t"); L=pd.read_csv("results_293T_analysis/fig2_qc/build_audit/bam.sizes",sep="\t",header=None,index_col=0)[1]; c="summit_ZNF282" if "summit_ZNF282" in d else "chip_summit_ZNF282"
print(sys.argv[1],"n",len(d),"past hg38 ends",int((d.end>d.chrom.map(L)).sum()),c,int((d[c].fillna(-1)>=0).sum()))
P
done; rm -f $W/x.bed $W/y.bed $W/u.bed
