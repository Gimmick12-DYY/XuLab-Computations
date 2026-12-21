#!/bin/bash
# De novo motif discovery on the lab's hg38 MACS2 peaks for the 34 TFs still
# without a motif + 5 positive controls (tfs.txt). prep -> array -> summary.
#   bash motif_analysis/denovo_macs2/submit_all.sh
set -euo pipefail
D=/work/users/d/y/dyy12/XuLab/motif_analysis/denovo_macs2
mkdir -p "${D}/logs"
N=$(grep -c . "${D}/tfs.txt")
P=$(sbatch --parsable "${D}/prep_sites.sbatch")
A=$(sbatch --parsable --dependency=afterok:${P} --array=0-$((N - 1))%8 "${D}/run_denovo.sbatch")
S=$(sbatch --parsable --dependency=afterany:${A} "${D}/summarize.sbatch")
echo "prep=${P} denovo=${A} (n=${N}) summary=${S}"
