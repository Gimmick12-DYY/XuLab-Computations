#!/bin/bash
# B7 chain: guide calls (FigShare, md5) -> stream HF HCT116 parquet (12 tasks, panel TF + NTC cells only) -> kd_response_v2 on HCT116 -> b7_score -> README + manifest_b7.
# Reuses kd_response/stream_b1.py and kd_response_v2.py unchanged (paths only). usage: bash b7_chain.sh
set -euo pipefail
X=/work/users/d/y/dyy12/XuLab; B=$X/regulatome/m4_validation/b7_hct116; K=$X/regulatome/m4_validation/kd_response; A=$X/data/x_atlas_orion/hct116; P=$X/regulatome/phase1; PY=/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python
mkdir -p $A $B/logs
j1=$(sbatch --parsable -J b7_calls -p general -c 1 --mem=2G -t 01:00:00 -o $B/logs/calls_%j.out --wrap "set -e; cd $A; curl -sSLf --retry 5 -o HCT116_filtered_guide_calls_per_cell.csv.gz https://ndownloader.figshare.com/files/59490731; echo '2f6a6c751e14c600dcc833964e90b1b2  HCT116_filtered_guide_calls_per_cell.csv.gz' | md5sum -c; curl -sSLf --retry 5 -o gene_metadata.parquet https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion/resolve/main/metadata/gene_metadata.parquet")
j2=$(sbatch --parsable -J b7_stream -p general -c 1 --mem=12G -t 03:00:00 --array=0-11 -o $B/logs/stream_%A_%a.out --wrap "cd $K; $PY -I stream_b1.py $P/panel_tf_genes.tsv $B/hct116_parquet_files.tsv \$SLURM_ARRAY_TASK_ID $A/stream_tmp/task\$SLURM_ARRAY_TASK_ID $A/panel_ntc_cells")
j3=$(sbatch --parsable -J b7_kd -p general -c 1 --mem=32G -t 03:00:00 -d afterok:$j1:$j2 -o $B/logs/kd_%j.out --wrap "cd $K; $PY -I kd_response_v2.py $A/panel_ntc_cells $A/gene_metadata.parquet $A/HCT116_filtered_guide_calls_per_cell.csv.gz $P/guide_stats.tsv $B/hct116_status_stub.tsv $B/kd_out")
j4=$(sbatch --parsable -J b7_score -p general -c 1 --mem=16G -t 00:45:00 -d afterok:$j3 -o $B/logs/score_%j.out --wrap "cd $B; $PY b7_score.py && bash b7_finish.sh \$SLURM_JOB_ID")
echo "calls $j1 stream $j2 kd $j3 score $j4" | tee -a $B/jobs.txt
