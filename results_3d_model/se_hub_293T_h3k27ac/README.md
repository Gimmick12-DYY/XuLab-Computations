# Parallel check: SE candidates from HEK293T H3K27ac (GSE246314)

A side check only. It does not replace the ENCODE HEK293 calls in `../se_hub/` and does not change any slide. Run 2026-11-01 on the login node. Log: `run.log`. Script: `scripts/01_call_se_293T.py`.

## Data
- GSE246314, H3K27ac ChIP-seq in HEK293T, 3 untreated replicates (GSM7866612-14). Peaks only: MACS3 narrowPeak, hg38, with input as background. No liftOver needed and no signal tracks. VPA-treated samples were not used.
- The full archive could not be downloaded (NCBI refused it or cut it off), so the 3 replicate files were fetched individually to `raw/`.

## Method
The same ROSE-style rules as `../se_hub/scripts/01_se_candidates.py`: peaks entirely within TSS +-2.5 kb excluded, 12.5 kb stitching, score = sum of signalValue x width, inflection-point cutoff. Consensus peaks = regions covered in at least 2 of 3 replicates; signal = mean across replicates of the highest overlapping signalValue. Each replicate was also called alone. Peak-signal proxy, not read density.

## Results
| set | SE candidates | ENCODE 342 overlapped | ENCODE top 50 overlapped | SE_0027 window |
|---|---|---|---|---|
| consensus (2 of 3) | 691 | 200 | 43 | called, chr19:1,244,631-1,276,947, rank 24 |
| rep 1 | 203 | 83 | 29 | not called (best 1,248,298-1,253,611, rank 263, below cutoff) |
| rep 2 | 181 | 97 | 38 | called, rank 19 |
| rep 3 | 501 | 170 | 42 | called, rank 22 |

- Consensus output: `HEK293T_SE_candidates_consensus_hg38.tsv`.
- The 293T call covers only the 3' part of ENCODE SE_0027 (chr19:1,203,658-1,267,059). The 5' part, 1,194,112-1,218,702, is a separate region just below the cutoff (rank 750 of all stitched regions).
- The hub core (chr19:1,254,122-1,254,517) lies inside the 293T call but has no consensus H3K27ac peak of its own.
- Hub partners inside a 293T call: PTBP1 and ENSG00000272473 (rank 87), TMEM259 (rank 636). RPS15 -3 kb and PTBP1 +7 kb are not in a 293T call, although they are in ENCODE SE_0025 and SE_0085.

## Caveats
- The inflection cutoff is unstable: 181-501 calls across replicates, 691 in the consensus. Total counts and the overlap with the 342 depend on it; the top ranks are steadier.
- Peaks only, so a proper ROSE run would need the raw reads and a Slurm job (not done).
