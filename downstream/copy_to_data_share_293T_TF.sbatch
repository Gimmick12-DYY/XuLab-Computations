#!/bin/bash
#SBATCH -J copy293T
#SBATCH -p general
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/downstream/logs/copy293T_%j.out
set -euo pipefail
SRC=/work/users/d/y/dyy12/XuLab/sc_TF_share
FRAG=/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment
DST=/vast/som/xujie_lab/data_share/293T_TF
LOG=/work/users/d/y/dyy12/XuLab/downstream/logs
mkdir -p "$DST/fragments"
# real copies, never overwrite existing destination files
rsync -rt --ignore-existing --no-links "$SRC/" "$DST/"
rsync -rt --ignore-existing --no-links "$FRAG"/TF.*.bed.gz "$DST/fragments/"
# verify: md5 of every source vs destination
( cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 md5sum ) > "$LOG/copy293T_src_sc.md5"
( cd "$DST" && md5sum -c --quiet "$LOG/copy293T_src_sc.md5" ) && echo "sc_TF_share: all checksums OK"
( cd "$FRAG" && md5sum TF.*.bed.gz ) > "$LOG/copy293T_src_frag.md5"
( cd "$DST/fragments" && md5sum -c --quiet "$LOG/copy293T_src_frag.md5" ) && echo "fragments: all checksums OK"
echo "files: src_sc=$(find $SRC -type f | wc -l) src_frag=$(ls $FRAG/TF.*.bed.gz | wc -l) dst_total=$(find $DST -type f | wc -l) dst_links=$(find $DST -type l | wc -l)"
du -sh "$DST"
