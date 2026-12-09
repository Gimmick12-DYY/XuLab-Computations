# m67 fold-change distribution (cutoff choice)

Question: the literal 50 % rule (up >= 1.5x or down <= 0.5x) gives 1,859 targets (median 10 per TF). Show the full distribution of knockdown fold changes so the cutoff can be judged.

Input: m57_report_q05.py prefix (LFC = mean over units of log2((KD + 0.1)/(NTC + 0.1)), OK mask, Z, CUR = 183,470 Stage 1 links), m50 unit CP10k for control expression.

Outputs (no new rule is adopted here):
- Table per cutoff c in {1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2}, symmetric (up >= c or down <= 1/c), plus literal 1.5 (down <= 0.5): targets up / down / total, share of all pairs, median and range per TF, TFs with >= 10, share also |z| >= 2, Stage 1 in both, precision, recall.
- Quantiles of log2 fold change (all pairs, and per TF median of the 99th percentile of |log2FC|).
- |log2FC| by control-expression decile (median, 90, 99 %).
- Figure: (a) histogram of log2FC, log y, cutoff lines; (b) targets per TF vs cutoff (median, IQR); (c) |log2FC| percentiles by expression decile. Palette C, slide and paper versions.
