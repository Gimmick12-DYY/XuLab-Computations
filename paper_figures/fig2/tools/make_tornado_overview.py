from PIL import Image, ImageDraw, ImageFont
import sys
D = sys.argv[1]
OF = "Own-first = share of 1,000 resamples in which our TF scores highest at its own block."
P = [
 ("fig2_tornado_r17A_input", "1. Current ChIP-defined tornado (R17A): sites unique to one ChIP, distal; bulk ChIP/input (grey) and our TF / 78-TF pool (red-blue), per row",
  "Own-first: CTCF 99.5%, ZNF777 93%, ZNF282 81%, ZIC2 21%, ZBTB7A 2%, MAZ 1%. Diagonal p 0.013; without CTCF 0.067. Only CTCF shows a visible peak."),
 ("fig2_tornado_r17A_input_agg", "2. Same R17A sites, aggregated (rows averaged into up to 50 groups per block)",
  "Same rates as page 1. Only the CTCF block shows our signal centred on its own ChIP; other blocks are noisy, with no own-block enrichment."),
 ("fig2_tornado_chipdeseq2", "3. Earlier try (R11): ChIP-differential peaks from DESeq2 on the bulk replicates (padj < 0.05, LFC > 1); bulk ChIP (grey), our raw (red)",
  "No own-first computed for this set. Summit-group 6x6 p 0.001 (no CTCF 0.008), driven by CTCF; no block lights up its own TF in our data."),
 ("fig2_tornado_chipdeseq2_imputed", "4. Same R11 rows, our imputed tracks",
  "Imputed 6x6 p 0.62: no specificity."),
 ("fig2_tornado_chipdeseq2_q1e5", "5. Earlier try (R13a): stricter ChIP-differential cutoff (padj < 1e-5); bulk ChIP (grey), our raw (red)",
  "No own-first computed. Every TF in our data is highest in the MAZ (promoter-rich) block."),
 ("fig2_tornado_chipdeseq2_q1e5_imputed", "6. Same R13a rows, our imputed tracks",
  "Imputed tracks follow accessibility; every TF is highest in the MAZ block."),
 ("fig2_tornado_r14A", "7. Earlier try (R14A): distal ChIP-differential sites, our TF minus pool",
  "Own-first (R15 bootstrap): CTCF 100%, ZNF777 75%, ZBTB7A 43%, ZIC2 38%, ZNF282 15%, MAZ 0%. Diagonal p 0.011; without CTCF 0.067."),
 ("fig2_tornado_r16_specific", "8. Earlier try (R16): strictly exclusive ChIP-differential sets",
  "No own-first computed: exclusive sets are tiny (ZBTB7A 10, ZNF777 4 sites)."),
 ("fig2_tornado_ourdiff_raw", "9. Opposite direction: sites differential in OUR raw data (one TF vs other 5, equal depth), then bulk ChIP at those sites",
  "At equal depth our data gives only 0-5 differential sites per TF, too few to test."),
 ("fig2_tornado_ourdiff_raw_fulldepth", "10. Opposite direction, full depth (summit +-250 bp sites): bulk ChIP (grey) at OUR differential sites (red)",
  "Our differential sites: CTCF 8, MAZ 12, ZBTB7A 5, ZIC2 11, ZNF282 1,000, ZNF777 1,000. Bulk ChIP lights only the 8 CTCF sites; ZNF282/ZNF777 ChIP are flat at their 1,000 sites."),
 ("fig2_tornado_ourdiff_raw_fulldepth_2kb", "11. Opposite direction, full depth, 2 kb windows",
  "Our differential windows: CTCF 45, MAZ 322, ZBTB7A 58, ZIC2 159, ZNF282 1,000, ZNF777 734. All six bulk ChIPs light up only the 45 CTCF windows (a shared hotspot); none lights its own block."),
 ("fig2_tornado_ourdiff_imputed", "12. Opposite direction: 1 kb bins differential in OUR imputed data, bulk ChIP at those bins",
  "Imputed differential bins: CTCF 90, MAZ 1,000 (of 293k, broad), ZBTB7A 1,000, ZIC2 62, ZNF777 1,000, ZNF282 0. Bulk ChIP is not specific to its own block (MAZ/ZIC2 ChIP highest across blocks)."),
 ("fig2_r21_motif_tornado", "13. Motif-anchored tornado (R21): top 1,000 motif hits in HEK293T ATAC peaks, centred on the motif; ChIP/input and our TF / pool, per row",
  "Own-first: CTCF 94%, MAZ 48%, ZNF282 47%, ZBTB7A 20%, ZIC2 12%. Diagonal p 0.033; without CTCF 0.17. Bulk ChIP peaks cleanly on own motif; ours only for CTCF."),
 ("fig2_r21_motif_tornado_agg", "14. Same R21 motif sites, aggregated",
  "Same rates as page 13. MAZ/ZBTB7A/ZIC2/ZNF282 dip at the centre of GC-rich motif blocks (the pool piles up there more than each TF)."),
 ("fig2_tornado_r24_chipdiff", "15. Round 24 forward: ChIP-differential regions (DESeq2, padj < 0.05, FC > 2) among regions that are both a ChIP peak and one of our raw peaks",
  "Own-first: CTCF 98%, ZBTB7A 98% (73 sites), ZNF777 31%, ZIC2 28%, MAZ 0%, ZNF282 0%. Diagonal p 0.036; without CTCF 0.033. Imputed p 0.86."),
 ("fig2_tornado_r24_imputeddiff", "16. Round 24 opposite: top 500 imputed-differential regions per TF within the same shared regions",
  "Bulk ChIP does not fit: diagonal p 0.71; without CTCF 0.61. The rates in the plot title are our own data, which is high here because it picked the sites."),
 ("fig2_tornado_r11_raw_vs_imputed", "17. Round 11 ChIP-differential sites (not filtered by our peaks), our raw and imputed side by side",
  "Own-first: raw CTCF 99%, ZNF777 67%, ZNF282 55%, ZIC2 48%, ZBTB7A 14%, MAZ 0%; diagonal p 0.003, without CTCF 0.017. Imputed p 0.75; without CTCF 0.71."),
 ("fig2_tornado_r25_imputeddiff_genome_signal", "18. Round 25 opposite, genome-wide: top 500 1 kb bins per TF from our imputed data only (no ChIP, no peak calls; bins in the top 5% of that TF's signal)",
  "Bulk ChIP does not fit: diagonal p 0.75; without CTCF 0.73. Bulk ChIP is nearly flat at these bins. Our raw and imputed columns are high because our data picked the sites."),
 ("fig2_r26A_cells", "19. Round 26A: round 11 ChIP-differential sites, our raw data with each cell counted once per site",
  "Own-first: CTCF 99%, ZNF777 69%, ZNF282 61%, ZIC2 58%, ZBTB7A 32%, MAZ 0%. Diagonal p 0.003; without CTCF 0.017, but 0.092 after removing read-heavy and bursty cells. Held-out sites: p 0.21 without CTCF."),
 ("fig2_r26B_slope_6x6", "20. Round 26B: does our raw signal rise with bulk ChIP fold change at the matching TF?",
  "Only CTCF rises (+0.07 log2 per fold-change group). Diagonal p 0.46; without CTCF 0.86."),
 ("fig2_tornado_r27_reverse_raw_L2", "21. Round 27 reverse, raw (main level): up to 2,000 of each TF's own lab peaks with our TF at least 1.2x over the 78-TF pool; sites not exclusive",
  "Bulk ChIP fit: only CTCF (own-first 1.00); diagonal p 0.12, without CTCF 0.52. Sites shared between TFs: 0.05-0.3%; all lab peaks before ranking: 3-18%. Level 1.5x gives the same sites."),
 ("fig2_tornado_r27_reverse_raw_L3", "22. Round 27 reverse, raw, no fold filter: top 2,000 lab peaks per TF by own signal; sites not exclusive",
  "Sites shared between TFs: 8-18%. Bulk ChIP fit: only CTCF; diagonal p 0.21, without CTCF 0.28. MAZ ChIP is highest at CTCF sites (54.6% carry a MAZ peak)."),
 ("fig2_tornado_r27_reverse_imputed_L2", "23. Round 27 reverse, imputed (main level): up to 2,000 1 kb bins per TF (top 5% own signal, at least 1.2x over the other 78); not exclusive",
  "Bulk ChIP fit: own-first CTCF 0, MAZ 0, ZBTB7A 0, ZIC2 0.34, ZNF282 0, ZNF777 0.23; diagonal p 0.65, without CTCF 0.61. ZBTB7A/ZIC2/ZNF777 ChIP are high in all three of those blocks alike. Level 1.5x gives the same sites."),
 ("fig2_tornado_r27_reverse_imputed_L3", "24. Round 27 reverse, imputed, no fold filter: top 2,000 bins per TF by own imputed signal",
  "About 90% of bins shared between TFs (Jaccard 0.48-0.68); 87% carry a MAZ ChIP peak. Every ChIP is the same in every block: diagonal p 0.63, without CTCF 0.54."),
 ("fig2_tornado_r28_shared_raw", "25. Round 28, raw, every site shared by >= 2 of the 6 TFs (another TF's lab peak within 250 bp); no fold filter, cap 2,000 (plot title still says Round 27)",
  "Blocks CTCF 621, MAZ 1,018, ZBTB7A 1,372, ZIC2 981, ZNF282 2,000, ZNF777 1,721; Jaccard 0.07-0.30. Bulk ChIP: only CTCF own-first (1.00); diagonal p 0.23, without CTCF 0.14. MAZ, ZIC2 and ZBTB7A ChIP are all highest at the CTCF sites."),
 ("fig2_tornado_r28_shared_raw_fc12", "26. Round 28, raw, shared by >= 2 TFs, our TF at least 1.2x over the 78-TF pool",
  "Bulk ChIP: only CTCF; diagonal p 0.25, without CTCF 0.19."),
 ("fig2_tornado_r28_shared_imputed", "27. Round 28, imputed, 1 kb bins in the top 5% of >= 2 of the 6 TFs; no fold filter",
  "Almost the same bins as round 27 no-filter (44% of shared bins are top for all 6). Every ChIP the same in every block: diagonal p 0.62, without CTCF 0.50."),
 ("fig2_tornado_r28_shared_imputed_fc12", "28. Round 28, imputed, shared by >= 2 TFs, at least 1.2x over the other 78",
  "ChIP highest in ZIC2/ZNF282/ZNF777 blocks for every ChIP alike; MAZ block lowest even for MAZ ChIP. Diagonal p 0.92, without CTCF 0.90."),
]
try:
    F1 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34); F2 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 28)
except Exception:
    F1 = F2 = ImageFont.load_default()
W = 2600; pages = []; thumbs = []


def wrap(dr, text, font, width):
    out, line = [], ""
    for w in text.split():
        t = (line + " " + w).strip()
        if dr.textlength(t, font=font) > width:
            out.append(line); line = w
        else:
            line = t
    return out + [line]


for f, title, cap in P:
    im = Image.open(f"{D}/{f}.png").convert("RGB"); sc = (W - 80) / im.width; im = im.resize((W - 80, int(im.height * sc)))
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    tl = wrap(tmp, title, F1, W - 80); cl = wrap(tmp, cap + " " + OF if "Own-first:" in cap else cap, F2, W - 80)
    H = 40 + 44 * len(tl) + 20 + im.height + 20 + 36 * len(cl) + 40
    pg = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(pg); y = 40
    for l in tl:
        dr.text((40, y), l, fill="black", font=F1); y += 44
    y += 20; pg.paste(im, (40, y)); y += im.height + 20
    for l in cl:
        dr.text((40, y), l, fill="#333333", font=F2); y += 36
    pages.append(pg); th = pg.copy(); th.thumbnail((640, 900)); thumbs.append(th)
pages[0].save(f"{D}/fig2_tornado_overview.pdf", save_all=True, append_images=pages[1:], resolution=200)
cols = 4; rows = (len(thumbs) + cols - 1) // cols; tw, thh = 650, 910
sheet = Image.new("RGB", (cols * tw, rows * thh), "white")
for i, t in enumerate(thumbs):
    sheet.paste(t, ((i % cols) * tw + 5, (i // cols) * thh + 5))
sheet.save(f"{D}/fig2_tornado_overview_contact.png"); print(len(pages), "pages")
