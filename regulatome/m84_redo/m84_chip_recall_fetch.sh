#!/bin/bash
# m84 (SPEC.md, "Added: ENCODE ChIP-seq peaks called again"): the three ENCODE alignments that were missing, md5 checked before they get their final name
set -u; D=/work/users/d/y/dyy12/XuLab/data
get() { o=$D/$2/$1.bam; [ -e $o ] && { echo "$o exists, left alone"; return 1; }; curl -sSfL --retry 5 --retry-delay 10 -C - -o $o.part https://www.encodeproject.org/files/$1/@@download/$1.bam || return 1; [ "$(md5sum < $o.part | cut -d' ' -f1)" = $3 ] || { echo "$1 md5 differs"; return 1; }; mv -n $o.part $o; echo "$1 md5 equals ENCODE, $(stat -c %s $o) bytes"; }
get ENCFF921GNM chip_reps c8dcb83ef64dfdd7419f2c7f32ea8e8e & a=$!; get ENCFF589XGU chip_reps 491479353a826b04e50e754f7259a50c & b=$!; get ENCFF029VLD chip_inputs 31fdf89dbd8622f2c5d616a1d2737b69 & c=$!
r=0; for p in $a $b $c; do wait $p || r=1; done; exit $r
