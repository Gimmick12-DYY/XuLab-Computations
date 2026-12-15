#!/bin/bash
# m85: submit all steps. ChIP first, bulk after it (uses the ChIP lists); halves then quality; thinning alongside.
cd /work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal; mkdir -p out/logs
a=$(sbatch --parsable -J m85chip -c 8 --mem=96G -t 8:00:00 run.sbatch cobinding m85_abc.py chip)
b=$(sbatch --parsable -J m85bulk -c 2 --mem=24G -t 1:00:00 --dependency=afterany:$a run.sbatch cobinding m85_bulk.py)
c=$(sbatch --parsable -J m85halves -c 4 --mem=200G -t 12:00:00 run.sbatch snapatac2 m85_halves.py)
d=$(sbatch --parsable -J m85quality -c 8 --mem=64G -t 4:00:00 --dependency=afterok:$c run.sbatch cobinding m85_quality.py)
e=$(sbatch --parsable -J m85thin -c 10 --mem=128G -t 8:00:00 run.sbatch cobinding m85_abc.py thin)
echo "chip $a bulk $b halves $c quality $d thin $e"
