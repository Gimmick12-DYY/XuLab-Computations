#!/usr/bin/env Rscript
# Pseudo-bulk the pmat (peaks x cells) by TF using TF1000cells.meta.csv.
# Writes raw counts (peaks x TF) as a gzipped TSV plus per-TF cell counts.
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(TRUE)
pmat_path <- args[1]; meta_path <- args[2]; out_dir <- args[3]
# optional 4th arg: downsample every TF to this many cells (seed 1) before summing
ds_n <- if (length(args) >= 4) as.integer(args[4]) else NA
pm <- readRDS(pmat_path)
message(sprintf("pmat %d x %d, class %s", nrow(pm), ncol(pm), class(pm)[1]))
meta <- read.csv(meta_path, stringsAsFactors = FALSE)
message("example colnames: ", paste(head(colnames(pm), 3), collapse = " "))
message("example meta barcodes: ", paste(head(meta$barcode, 3), collapse = " "))
idx <- match(colnames(pm), meta$barcode)
message(sprintf("matched %d / %d pmat cells to meta", sum(!is.na(idx)), ncol(pm)))
keep <- !is.na(idx)
if (!is.na(ds_n)) {
  set.seed(1)
  tf_all <- meta$TF[idx]
  pick <- unlist(lapply(split(which(keep), tf_all[keep]), function(v) if (length(v) > ds_n) sample(v, ds_n) else v))
  keep <- seq_along(keep) %in% pick
  message(sprintf("downsampled to <= %d cells per TF: %d cells kept", ds_n, sum(keep)))
}
tf <- factor(meta$TF[idx[keep]])
ind <- sparseMatrix(i = seq_along(tf), j = as.integer(tf), x = 1,
                    dims = c(length(tf), nlevels(tf)), dimnames = list(NULL, levels(tf)))
agg <- as.matrix(pm[, keep] %*% ind)
ncell <- table(tf)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
df <- data.frame(peak = rownames(pm), agg, check.names = FALSE)
con <- gzfile(file.path(out_dir, if (is.na(ds_n)) "pmat_tf_counts.tsv.gz" else sprintf("pmat_tf_counts_ds%d.tsv.gz", ds_n)), "w")
write.table(df, con, sep = "\t", quote = FALSE, row.names = FALSE); close(con)
write.table(data.frame(TF = names(ncell), n_cells = as.integer(ncell)),
            file.path(out_dir, if (is.na(ds_n)) "tf_cell_counts.tsv" else sprintf("tf_cell_counts_ds%d.tsv", ds_n)), sep = "\t", quote = FALSE, row.names = FALSE)
message("done")
