#!/bin/bash
#SBATCH -J m64folds
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 00:10:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml/out/m64_folds_commit_%j.log
cd /work/users/d/y/dyy12/XuLab
sha256sum -c regulatome/m64_stage2_ml/tf_folds.tsv.sha256 --status -- 2>/dev/null || (cd regulatome/m64_stage2_ml && sha256sum -c tf_folds.tsv.sha256) || exit 1
git add regulatome/m64_stage2_ml/tf_folds.tsv regulatome/m64_stage2_ml/tf_folds.tsv.sha256 && git commit -q -m "Add- m64 TF folds" && git log --oneline -1
