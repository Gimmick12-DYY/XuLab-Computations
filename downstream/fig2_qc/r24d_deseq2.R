#!/usr/bin/env Rscript
# Round 24d (round13/SPEC24.md 4): DESeq2 ~ ChIP (6 levels) on the shared regions; per TF contrast = TF minus mean of
# the other 5; ashr shrinkage. Usage: Rscript r24d_deseq2.R chip|raw -> round13/r24/deseq2_<arm>_<TF>.tsv.gz, deseq2_<arm>_summary.tsv
suppressPackageStartupMessages({library(DESeq2); library(ashr)})
arm <- commandArgs(TRUE)[1]
o <- "/work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r24"
cnt <- as.matrix(read.delim(gzfile(file.path(o, paste0("counts_", arm, ".tsv.gz"))), check.names = FALSE)); storage.mode(cnt) <- "integer"
lv <- c("CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF282", "ZNF777")
cd <- data.frame(row.names = colnames(cnt), ChIP = factor(sub("_.*", "", colnames(cnt)), levels = lv))
dds <- DESeqDataSetFromMatrix(cnt, cd, ~ ChIP)
dds <- estimateSizeFactors(dds, type = if (arm == "raw") "poscounts" else "ratio")
dds <- DESeq(dds, quiet = TRUE)
dmed <- median(dispersions(dds), na.rm = TRUE); rn <- resultsNames(dds)
cat(arm, "regions", nrow(dds), "samples", ncol(dds), "size factors", round(sizeFactors(dds), 3), "dispersion median", dmed, "\n")
S <- list()
for (tf in lv) {
  cv <- setNames(numeric(length(rn)), rn)
  for (x in setdiff(lv, tf)) if (x != lv[1]) cv[paste0("ChIP_", x, "_vs_", lv[1])] <- -1 / 5
  if (tf != lv[1]) cv[paste0("ChIP_", tf, "_vs_", lv[1])] <- 1
  res <- results(dds, contrast = cv)
  sh <- lfcShrink(dds, contrast = cv, res = res, type = "ashr", quiet = TRUE)
  out <- data.frame(lfc = sh$log2FoldChange, lfc_mle = res$log2FoldChange, padj = res$padj, baseMean = res$baseMean)
  write.table(out, gzfile(file.path(o, paste0("deseq2_", arm, "_", tf, ".tsv.gz"))), sep = "\t", quote = FALSE, row.names = FALSE)
  ok <- !is.na(out$padj)
  S[[tf]] <- data.frame(arm = arm, TF = tf, dispersion_median = dmed, n_hits = sum(ok & out$padj < .05 & out$lfc > 1),
                        n_hits_1e5 = sum(ok & out$padj < 1e-5 & out$lfc > 1), n_padj05 = sum(ok & out$padj < .05),
                        n_padj05_mle_lfc1 = sum(ok & out$padj < .05 & out$lfc_mle > 1))
  print(S[[tf]])
}
write.table(do.call(rbind, S), file.path(o, paste0("deseq2_", arm, "_summary.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
