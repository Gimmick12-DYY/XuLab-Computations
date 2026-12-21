# M0 shared universe (hg38)

Built by build_m0.py from GENCODE v46 basic (data/gencode_v46/, md5 OK), data/HEK293T_ATAC_union3.bed.gz,
data/HEK293T_chromHMM18.bed.gz and the ENCODE blacklist v2 (downstream/cache/hg38-blacklist.v2.bed.gz).

- genes.tsv: 39,310 genes (20,052 protein-coding, 19,258 lncRNA; chr1-22, X, Y). TSS from the Ensembl_canonical
  transcript (37,574), otherwise the most upstream basic transcript (1,736). Columns: gene_id, symbol, type, chrom, tss (1-based), strand, tss_source.
- exons.bed: merged exons of protein-coding genes (216,890 intervals).
- tss_1kb.bed: TSS +/- 1 kb.
- elements.bed (chrom, start, end, element_id, type): union3 ATAC plus ChromHMM states TssA, TssFlnk, TssFlnkU,
  TssFlnkD, EnhA1, EnhA2, EnhG1, EnhG2, EnhWk. Merged within 200 bp and blacklist removed. Elements overlapping
  TSS +/- 1 kb = promoter (kept whole). All other elements = distal, with protein-coding exons subtracted and fragments < 50 bp dropped.
  95,592 elements: 17,154 promoter, 78,438 distal; median width 671 bp (promoter 2,200, distal 588).
- elements_with_bivalent.bed: same, plus TssBiv and EnhBiv (97,213 elements).
Caveat: 3,095 elements are > 5 kb (max 59 kb), from chained TSS/flank/enhancer segments. Consider tiling them before M1.

## elements_final.bed (use this one)
Source: elements_with_bivalent.bed (active states + TssBiv + EnhBiv; ReprPC not used). Parents > 2 kb were tiled by
tile_elements.py: 1 kb tiles centred on union3 ATAC peak midpoints (overlapping tiles merged), remaining stretches cut into
~1 kb pieces, pieces < 300 bp merged into a neighbour. Tiles are re-typed: promoter if the tile overlaps TSS +/- 1 kb, else distal.
Columns: chrom, start, end, element_id (F......), type, parent_id (E...... in elements_with_bivalent.bed), parent_type.
elements_final.bed: 159965 elements from 97213 parents (19341 parents > 2000 bp tiled); promoter 39794, distal 120171; median width 928, max 3075, min 50; widths > 2 kb: 50

## elements_v2.bed (2026-10-28): active/bivalent + repressive states
Built by build_m0_v2.py. elements_final.bed is kept unchanged (same F...... ids) and each tile gets a class: bivalent if
TssBiv+EnhBiv bp > other-state bp, else promoter (TSS +/- 1 kb) or distal_active. Added ChromHMM ReprPC+ReprPCWk (polycomb),
ZNF/Rpts (znf_rpts) and Het (het): merged per class, blacklist removed, anything overlapping elements_final subtracted,
pieces < 50 bp dropped, NO exon mask (KRAB-ZNF 3' exons are real targets), parents > 2 kb cut into ~1 kb tiles (R...... ids,
parent_id Q......). Columns: chrom, start, end, element_id, type (promoter/distal/repressive), parent_id, parent_type, class.
               elements     Mb  median_bp
class                                    
promoter        31907.0   31.5     1000.0
distal_active  113075.0   88.1      864.0
bivalent        14983.0   13.8      982.0
polycomb       101016.0  101.8     1000.0
znf_rpts        41727.0   41.6     1000.0
het             93306.0   86.0      992.0
total          396014.0  362.9      991.0
