#!/bin/bash
# Writes README.md, then manifest_b7.sha256 last. usage: b7_finish.sh <score_job_id>
set -euo pipefail; cd /work/users/d/y/dyy12/XuLab/regulatome/m4_validation/b7_hct116
cat > README.md <<RME
# B7: frozen HEK293T lists vs X-Atlas/Orion HCT116 knockdown
First HCT116 read, fourth Perturb-seq read overall. Score job $1, finished $(date -u +%FT%TZ); chain in jobs.txt.
Spec: SPEC.md (relayed text). Frozen spec sha256 (project folder): a329c102438d753936a67ffbc91b68ae8dbb7723cfac70f19138bc1c74ddf170 with Addendum 1 (HF parquet route, recorded before any read); before Addendum 1: d2a97c5b253233332d5070a66815ccafcd2737fb6416c58627eaefb4b6681009. Saved copy sha256: $(sha256sum SPEC.md | cut -d' ' -f1); bytes differ because the copy was relayed as text.
Source change from the spec: the spec names the FigShare h5ad (10.25452/figshare.plus.29190726, HCT116_filtered_dual_guide_cells.h5ad, 209 GB). Cells were instead streamed from the same release on HuggingFace (Xaira-Therapeutics/X-Atlas-Orion, data/HCT116_Batch*.parquet, 109 files, 46.6 GB) with kd_response/stream_b1.py, as for HEK293T (B1), keeping panel-TF and Non-Targeting cells only; sgRNA UMIs from FigShare HCT116_filtered_guide_calls_per_cell.csv.gz (md5 2f6a6c751e14c600dcc833964e90b1b2). Recorded as spec Addendum 1 in the design thread before any read.
Processing: kd_response/kd_response_v2.py unchanged (paths only): pass_guide_filter cells, NTC from the same GEM, Arm 1 = per-GEM NTC Q3 sgRNA-UMI cut, Arm 2 = all cells, >= 50 cells per unit, universe = genes detected in >= 10% of NTC cells. Dual-guide TFs from phase1/guide_stats.tsv (library counts); phase-1 KD columns are NA (hct116_status_stub.tsv; HEK-only QC).
Lists: b6_core/lists (a)-(e), frozen, verified via manifest_b6 and r5_core manifest_v7 at start. A TF enters if >= 50 (a) genes are in the universe; a list with < 10 universe genes is NA.
Scoring: b7_score.py (b3b4 load/score/bstat, seed 20261111 = 20261109+2). Ceiling weights from HCT116 half/construct replicate r (reliability_ceilings.tsv). Decision rule outcome: decision.txt.
Outputs: pooled.tsv, per_tf.tsv, reliability_ceilings.tsv, decision.txt, kd_out/ (matrices), logs/. manifest_b7.sha256 written last.
RME
find . -type f ! -name manifest_b7.sha256 ! -path './logs/*' | sort | xargs sha256sum > manifest_b7.sha256; sha256sum manifest_b7.sha256
