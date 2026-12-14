# Round 24g: DESeq2 on Poisson-simulated counts with the observed per-TF region means (no extra variation): dispersion and hits
suppressPackageStartupMessages({library(DESeq2); library(ashr)})
o <- "/work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r24"; lv <- c("CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF282", "ZNF777")
for (f in c("counts_raw.tsv.gz", "counts_sim.tsv")) {
  x <- as.matrix(read.delim(file.path(o, f))); storage.mode(x) <- "integer"
  d <- DESeqDataSetFromMatrix(x, data.frame(row.names = colnames(x), ChIP = factor(sub("_.*", "", colnames(x)), levels = lv)), ~ChIP)
  d <- DESeq(estimateSizeFactors(d, type = "poscounts"), quiet = TRUE); rn <- resultsNames(d); m <- mcols(d)
  cat(f, "dispersion median final", median(dispersions(d), na.rm = TRUE), "gene-wise", median(m$dispGeneEst, na.rm = TRUE), "share gene-wise < 1e-6", mean(m$dispGeneEst < 1e-6, na.rm = TRUE), "\n")
  for (t in lv) { cv <- setNames(numeric(length(rn)), rn); for (y in setdiff(lv, c(t, "CTCF"))) cv[paste0("ChIP_", y, "_vs_CTCF")] <- -1/5
    if (t != "CTCF") cv[paste0("ChIP_", t, "_vs_CTCF")] <- 1
    r <- results(d, contrast = cv); s <- lfcShrink(d, contrast = cv, res = r, type = "ashr", quiet = TRUE)
    cat("  ", t, "hits", sum(r$padj < .05 & s$log2FoldChange > 1, na.rm = TRUE), "\n") }
}
