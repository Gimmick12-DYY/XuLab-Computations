# Independent genome-build check of TF1000cells.pmat.mtx.rds peak coordinates
suppressMessages({library(Matrix); library(GenomicRanges); library(rtracklayer)})
out <- "/work/users/d/y/dyy12/XuLab/results_293T_analysis/pmat_genome_check"
repo <- "/work/users/d/y/dyy12/XuLab"
m <- readRDS(file.path(repo, "data/TF1000cells.pmat.mtx.rds"))
pn <- rownames(m); rm(m); gc()
p <- do.call(rbind, strsplit(sub(":", "-", pn), "-"))
pk <- GRanges(p[,1], IRanges(as.integer(p[,2]) + 1L, as.integer(p[,3])))
cat("peaks:", length(pk), "\n"); print(table(seqnames(pk))[1:25])
write.table(data.frame(p[,1], as.integer(p[,2]), as.integer(p[,3]), pn), file.path(out, "pmat_peaks_raw.bed"),
            quote=FALSE, sep="\t", row.names=FALSE, col.names=FALSE)
res <- list()

## 1. chromosome ends
hg38 <- read.table(file.path(repo, "downstream/cache/hg38.chrom.sizes"), col.names=c("chr","len"))
hg19 <- data.frame(chr=paste0("chr", c(1:22,"X","Y")), len=c(249250621,243199373,198022430,191154276,180915260,
  171115067,159138663,146364022,141213431,135534747,135006516,133851895,115169878,107349540,102531392,90354753,
  81195210,78077248,59128983,63025520,48129895,51304566,155270560,59373566))
ends <- tapply(end(pk), as.character(seqnames(pk)), max)
ce <- merge(data.frame(chr=names(ends), max_peak_end=as.numeric(ends)), hg19, by="chr")
ce <- merge(ce, setNames(hg38, c("chr","hg38_len")), by="chr"); names(ce)[3] <- "hg19_len"
ce$beyond_hg19 <- sapply(ce$chr, function(c) sum(end(pk)[as.character(seqnames(pk))==c] > ce$hg19_len[ce$chr==c]))
ce$beyond_hg38 <- sapply(ce$chr, function(c) sum(end(pk)[as.character(seqnames(pk))==c] > ce$hg38_len[ce$chr==c]))
print(ce); write.table(ce, file.path(out, "chrom_ends.tsv"), sep="\t", quote=FALSE, row.names=FALSE)

## 2. TSS proximity: hg19 (UCSC knownGene) vs hg38 (Ensembl v86) protein-coding gene TSS
suppressMessages({library(TxDb.Hsapiens.UCSC.hg19.knownGene); library(EnsDb.Hsapiens.v86)})
t19 <- resize(suppressMessages(genes(TxDb.Hsapiens.UCSC.hg19.knownGene)), 1, "start")
t38 <- resize(genes(EnsDb.Hsapiens.v86, filter=GeneBiotypeFilter("protein_coding")), 1, "start")
seqlevelsStyle(t38) <- "UCSC"
std <- paste0("chr", c(1:22,"X","Y"))
t19 <- keepSeqlevels(t19, intersect(std, seqlevels(t19)), "coarse")
t38 <- keepSeqlevels(t38, intersect(std, seqlevels(t38)), "coarse")
pks <- keepSeqlevels(pk, intersect(std, seqlevels(pk)), "coarse")
f <- function(peaks, tss, w=500) mean(overlapsAny(peaks, resize(tss, 2*w, "center")))
f2 <- function(tss, peaks, w=500) mean(overlapsAny(resize(tss, 2*w, "center"), peaks))
# Also a null: shift peaks by 50 kb to estimate the background
tss_tab <- data.frame(test=c("peaks within 500bp of hg19 TSS","peaks within 500bp of hg38 TSS",
  "hg19 TSS covered by a peak","hg38 TSS covered by a peak","null: shifted 50kb, hg19 TSS","null: shifted 50kb, hg38 TSS"),
  frac=c(f(pks,t19), f(pks,t38), f2(t19,pks), f2(t38,pks), f(shift(pks,50000),t19), f(shift(pks,50000),t38)))
print(tss_tab)

## 3. liftOver hg19->hg38 then compare raw vs lifted overlap with hg38 references
ch <- import.chain(file.path(repo, "downstream/cache/hg19ToHg38.over.chain"))
lo <- liftOver(pks, ch); ok <- elementNROWS(lo) == 1
lifted <- unlist(lo[ok]); cat("lifted 1:1:", sum(ok), "of", length(pks), "\n")
rawsub <- pks[ok]
rd <- function(fn) { x <- read.table(fn, sep="\t", fill=TRUE, comment.char="#", quote="")[,1:3]
  x <- x[grepl("^chr", x[,1]),]; GRanges(x[,1], IRanges(x[,2]+1, x[,3])) }
refs <- list(
  OmniATAC_idr = file.path(repo, "data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz"),
  ATAC_gse152177 = file.path(repo, "data/HEK293T_ATAC_gse152177_wt_MACS2.narrowPeak.gz"),
  lab_MACS2_CTCF = "/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/TF.CTCF/TF.CTCF_peaks.narrowPeak",
  CTCF_bound_cCRE_GRCh38 = file.path(repo, "downstream/cache/GRCh38-cCREs.CTCF-bound.bed"),
  SCREEN_293T_cCRE = file.path(repo, "downstream/cache/SCREEN-293T-cCRE-ENCFF529BOG.bed"))
ov <- do.call(rbind, lapply(names(refs), function(n) { r <- rd(refs[[n]])
  data.frame(reference=n, n_ref=length(r), raw_coords=mean(overlapsAny(rawsub, r)), lifted_hg38=mean(overlapsAny(lifted, r))) }))
print(ov)

## 4. hg38 assembly gaps (N runs): raw coordinates that fall in hg38 N sequence
suppressMessages(library(BSgenome.Hsapiens.UCSC.hg38))
sq <- getSeq(BSgenome.Hsapiens.UCSC.hg38, trim(GRanges(seqnames(pks), ranges(pks), seqinfo=seqinfo(BSgenome.Hsapiens.UCSC.hg38)[std])))
nfrac <- letterFrequency(sq, "N", as.prob=TRUE)[,1]
sql <- getSeq(BSgenome.Hsapiens.UCSC.hg38, lifted)
nfl <- letterFrequency(sql, "N", as.prob=TRUE)[,1]
gc_raw <- mean(letterFrequency(sq, "GC", as.prob=TRUE)[,1]); gc_l <- mean(letterFrequency(sql, "GC", as.prob=TRUE)[,1])
seq_tab <- data.frame(test=c("peaks >50% N in hg38 (raw coords)","peaks >50% N in hg38 (lifted)","mean GC on hg38 (raw)","mean GC on hg38 (lifted)"),
  value=c(sum(nfrac>0.5), sum(nfl>0.5), gc_raw, gc_l))
print(seq_tab)
write.table(rbind(setNames(tss_tab,c("test","value")), seq_tab), file.path(out, "tss_and_sequence.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
write.table(ov, file.path(out, "overlap_raw_vs_lifted.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
