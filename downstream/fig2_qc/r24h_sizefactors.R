# Round 24h: same DESeq2 model and cutoffs, size factors from DESeq2 (as run) vs total library reads vs reads in regions
suppressPackageStartupMessages({library(DESeq2); library(ashr)})
b <- "/work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc"; lv <- c("CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF282", "ZNF777")
ri <- read.delim(file.path(b, "round11_chipdeseq2/readinfo.tsv")); chiplib <- setNames(ri$reads_counted, paste0(ri$ChIP, "_rep", ri$rep))
I <- read.delim(file.path(b, "round13/r24/r24g_counts.tsv")); cg <- strsplit(I$cells_grp, "/")
rawlib <- unlist(lapply(seq_along(lv), function(i) setNames(I$reads[i] * as.numeric(cg[[i]]) / I$cells[i], paste0(I$TF[i], "_grp", 0:2))))
A <- list(raw = list("round13/r24/counts_raw.tsv.gz", "poscounts", rawlib), chip_r24 = list("round13/r24/counts_chip.tsv.gz", "ratio", chiplib), chip_r11 = list("round11_chipdeseq2/counts.tsv.gz", "ratio", chiplib))
out <- list()
for (a in names(A)) for (sf in c("deseq2", "library", "in_regions")) {
  x <- as.matrix(read.delim(file.path(b, A[[a]][[1]]))); storage.mode(x) <- "integer"
  d <- DESeqDataSetFromMatrix(x, data.frame(row.names = colnames(x), ChIP = factor(sub("_.*", "", colnames(x)), levels = lv)), ~ChIP)
  if (sf == "deseq2") d <- estimateSizeFactors(d, type = A[[a]][[2]]) else { s <- if (sf == "library") A[[a]][[3]][colnames(x)] else colSums(x); sizeFactors(d) <- s / exp(mean(log(s))) }
  d <- suppressMessages(DESeq(d, quiet = TRUE)); rn <- resultsNames(d); h <- c()
  for (t in lv) { cv <- setNames(numeric(length(rn)), rn); for (y in setdiff(lv, c(t, "CTCF"))) cv[paste0("ChIP_", y, "_vs_CTCF")] <- -1/5
    if (t != "CTCF") cv[paste0("ChIP_", t, "_vs_CTCF")] <- 1
    r <- results(d, contrast = cv); s <- lfcShrink(d, contrast = cv, res = r, type = "ashr", quiet = TRUE); h[t] <- sum(r$padj < .05 & s$log2FoldChange > 1, na.rm = TRUE) }
  cat(a, sf, "SF", round(sizeFactors(d), 2), "hits", paste(lv, h), "\n"); out[[paste(a, sf)]] <- data.frame(counts = a, size_factor = sf, dispersion = median(dispersions(d), na.rm = TRUE), t(h)) }
o <- do.call(rbind, out); print(o, row.names = FALSE); write.table(o, file.path(b, "round13/r24/r24h_sizefactors.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
