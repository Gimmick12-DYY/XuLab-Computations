#!/bin/bash
# submits the redo (SPEC.md, amendment 3) after m84_top.py has been run and looked at
cd /work/users/d/y/dyy12/XuLab/regulatome/m84_redo
q() { local n c m t d x id; n=$1; c=$2; m=$3; t=$4; d=$5; x=$6; shift 6; id=$(sbatch --parsable -J m84$n -c $c --mem=$m -t $t ${d:+--dependency=afterok:$d} $x run_step.sbatch "$@"); echo "$n $id" >&2; echo $id; }
q stage1 12 48G 3:00:00 "" "" cob m84_stage1.py >/dev/null
q beforeafter 2 24G 2:00:00 "" "" cob m84_before_after.py >/dev/null
M84_LINKS=current_top1000 q beforeafterC 2 24G 2:00:00 "" "" cob m84_before_after.py >/dev/null
q cv 12 24G 2:00:00 "" "" cob m84_cv.py >/dev/null
q network 1 24G 1:00:00 "" "" cob m84_network.py >/dev/null
h=$(q hubs 2 48G 1:00:00 "" "" cob m84_hubs.py hubs); h=$(q edges 8 72G 1:30:00 $h "" cob m84_hubs.py edges); h=$(q audit 1 32G 0:30:00 $h "" cob m84_hubs.py audit); q browser 1 8G 0:20:00 $h "" cob m84_hubs.py fig >/dev/null
n=$(q counts 8 64G 4:00:00 "" "" cob m84_counts.py); b=$(q chmmbuild 2 48G 3:00:00 "" "" cob m84_chmm.py build); f=$(q chmmfit 4 32G 3:00:00 $b --array=0-23 boltz m84_chmm.py fit); q chmmsum 2 24G 2:00:00 $f "" cob m84_chmm.py summary >/dev/null
m=$(q matfit 4 32G 2:00:00 $f --array=0-1 boltz m84_matrix.py fit); m=$(q matrix 2 32G 2:00:00 $m "" cob m84_matrix.py matrix); q matplot 2 32G 1:00:00 $m "" cob m84_matrix.py plots >/dev/null
p=$(q panfeat 8 64G 2:00:00 $n "" cob m84_panel.py features); p=$(q panfit 8 32G 8:00:00 $p:$b --array=0-63%16 boltz m84_panel.py fit); p=$(q paneval 8 48G 3:00:00 $p "" cob m84_panel.py eval); q panplot 2 48G 1:00:00 $p "" cob m84_panel.py plots >/dev/null
