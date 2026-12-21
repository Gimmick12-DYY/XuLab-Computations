"""Add the 12/20/26 linkage section (4 slides) to the TOP of the local deck, in place.

Slides: date divider; linkage outcomes (all peaks per TF); how published ABC handles contact;
current links on called Hi-C loops. Figures from make_linkage_figures.py (same folder).
Usage: python3 build_linkage_slides.py "<deck.pptx>"   (edits that file in place, no backup)
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DECK = Path(sys.argv[1])
TAG = "LINK1220"
INK, GREY, HEAD, HL = RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59), RGBColor(0xE3, 0xE3, 0xE3), RGBColor(0xFC, 0xE9, 0xA8)
SRC = ("Source: Longleaf XuLab/regulatome/m84_redo/out/binding_histone/ (counts_contact_at_least_1.5_times_typical_*.tsv, "
       "chip_sweep_swapped.tsv, chip_sweep_per_TF*.tsv). Figures: ~/Desktop/HEK293T-ATGTAG/findings_slides/linkage_1220/.")

prs = Presentation(str(DECK))
if any(TAG in sh.name for s in prs.slides for sh in s.shapes):
    sys.exit("linkage 12/20 slides already in the deck; nothing done")
L_TITLE = next(l for l in prs.slide_layouts if l.name == "Title Slide")
L_BODY = next(l for l in prs.slide_layouts if l.name == "Title and Content")


def blank(layout):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    return s


def text(slide, name, x, y, w, h, lines, size, color=INK, bold=False, font="Cambria", space=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = f"{TAG}-{name}"
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        parts = ln if isinstance(ln, list) else [(ln, bold)]
        for t, b in parts:
            r = p.add_run()
            r.text = t
            r.font.size, r.font.name, r.font.bold = Pt(size), font, b
            r.font.color.rgb = color
    return tb


def header(slide, title, subtitle):
    text(slide, "title", 0.17, 0.12, 12.9, 0.57, [title], 28, bold=True)
    text(slide, "subtitle", 0.33, 0.68, 12.69, 0.4, [subtitle], 15, color=GREY)


def table(slide, name, x, y, widths, rows, size=12, row_h=0.36, bold_rows=(), fills=None):
    shp = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows)))
    shp.name = f"{TAG}-{name}"
    tb = shp.table
    for j, w in enumerate(widths):
        tb.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.fill.solid()
            c.fill.fore_color.rgb = HEAD if i == 0 else (fills.get((i, j), RGBColor(0xFF, 0xFF, 0xFF)) if fills else RGBColor(0xFF, 0xFF, 0xFF))
            p = c.text_frame.paragraphs[0]
            c.text_frame.word_wrap = True
            r = p.add_run()
            r.text = val
            r.font.size, r.font.name = Pt(size), "Cambria"
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = INK
    return shp


def picture(slide, name, png, x, y, w):
    pic = slide.shapes.add_picture(str(HERE / png), Inches(x), Inches(y), width=Inches(w))
    pic.name = f"{TAG}-{name}"
    return pic


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


new = []

# 1. date divider
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "12/20/26 Regulome linkage: current outcomes"
s.shapes.title.name = f"{TAG}-divider"
sub = [ph for ph in s.placeholders if ph.placeholder_format.idx == 1][0]
sub.text = "ABC-style rule with all peaks per TF; how published ABC handles contact; overlap with Hi-C loops"
sub.name = f"{TAG}-divider-subtitle"
new.append(s)

# 2. linkage outcomes
s = blank(L_BODY)
header(s, "Regulome- linkage rule: current outcomes",
       "Binding \u00d7 H3K27ac (H3K27me3 for 7 repressors), all peaks per TF; judged against Perturb-seq knockdown genes")
table(s, "table-outcomes", 0.3, 1.3, [2.45, 1.3, 1.45, 1.45, 1.15], [
    ["Binding input", "Genes per TF (median)", "Precision % (random)", "Recall % (random)", "Ratio to random"],
    ["ChIP-seq, 19 TFs", "2,926", "3.11 (2.81)", "41.0 (37.0)", "1.11"],
    ["Ours q < 0.05, same 19 TFs", "3,271", "2.25 (2.23)", "27.2 (26.9)", "1.01"],
    ["Ours, 77 TFs", "2,602", "3.15 (3.16)", "31.5 (31.6)", "1.00"],
    ["Imputed, 76 TFs", "9,034", "2.73 (2.73)", "74.1 (74.3)", "1.00"],
], size=12, row_h=0.42, bold_rows=(1,))
text(s, "takeaway", 0.3, 3.55, 7.8, 0.4, ["Only ChIP-seq input beats matched random."], 16, bold=True)
text(s, "note", 0.3, 4.05, 7.8, 2.9, [
    "Rule: own peaks, every peak kept (no peak-strength cutoff). A peak links to a gene if its share of the gene's total "
    "is \u2265 0.02 within 100 kb and the Hi-C contact is at least 1.5\u00d7 typical for that distance, beyond the neighbouring 5 kb bin.",
    "Random = matched random gene sets; ratio = precision / matched random. Recall in % of Perturb-seq genes.",
    "ChIP-seq, own TF over swapped TF: 1.10, p < 0.001.",
    "Per TF above 1 (ChIP-seq): ZNF143 2.16, ZNF777 1.28, FOXK1 1.16, SETDB1 1.10, CTCF 1.06. None in ours.",
], 12, color=GREY, space=5)
picture(s, "fig-precision", "fig_precision_vs_random.png", 8.45, 1.3, 4.6)
notes(s, "All peaks per TF are kept, so no peak-cutoff sweep is shown. " + SRC)
new.append(s)

# 3. how published ABC handles contact
s = blank(L_BODY)
header(s, "Regulome- how published ABC handles contact",
       "ABC puts no cutoff on contact; its only threshold is on the final score. The 1.5\u00d7 contact requirement is ours")
hl = {(r, 3): HL for r in (4,)}
table(s, "table-abc", 0.3, 1.3, [1.35, 2.25, 2.35, 2.35], [
    ["", "ABC paper (Fulco 2019)", "ABC code we run (v1.1.2)", "Our rule"],
    ["Activity", "\u221a(DNase \u00d7 H3K27ac)", "\u221a(DNase or ATAC \u00d7 H3K27ac)", "Binding strength \u00d7 H3K27ac (H3K27me3 for 7 repressors)"],
    ["Contact", "Normalised Hi-C + a distance term", "Normalised Hi-C + a distance term", "As ABC code v1.1.2"],
    ["Distance term", "Contact expected at 1 Mb, the same for every pair", "Contact expected at the pair's own distance (~22\u00d7 larger at 50 kb)", "As ABC code v1.1.2"],
    ["Cutoff on contact", "None", "None", "Hi-C \u2265 1.5\u00d7 typical for that distance, beyond the neighbouring 5 kb bin (our addition)"],
    ["No Hi-C", "Fitted power law", "Fitted power law", "As ABC code v1.1.2"],
    ["Window", "5 Mb", "5 Mb", "100 kb"],
    ["Threshold", "Score \u2265 0.02 (share of the gene's total in the window)", "Score \u2265 0.02", "Share \u2265 0.02"],
], size=11, row_h=0.5, fills=hl)
picture(s, "fig-distance-term", "fig_abc_distance_term.png", 8.85, 1.3, 4.2)
text(s, "note", 0.3, 5.55, 8.3, 1.6, [
    "Score = activity \u00d7 contact for one element, divided by the sum over all elements within the window of the gene.",
    "Distance term (right): with the ABC default power-law exponent (\u03b3 = 1.024) the term v1.1.2 adds at 50 kb is ~22\u00d7 the term in the 2019 paper, "
    "so v1.1.2 leans more on distance and less on the measured Hi-C at short range.",
], 12, color=GREY, space=5)
notes(s, "Fulco et al., Nat Genet 2019 (ABC model); ABC-Enhancer-Gene-Prediction v1.1.2 (Broad), default hic_pseudocount_distance "
         "adds the power-law contact at the pair's own distance (floored at 5 kb). Our 1.5x-typical Hi-C requirement is not part of either.")
new.append(s)

# 4. links on Hi-C loops
s = blank(L_BODY)
header(s, "Regulome- linkage \u00b7 current links on called Hi-C loops",
       "About 5% of all links sit on a loop; links > 20 kb are on loops somewhat more often than random, most for ChIP-seq")
picture(s, "fig-loops", "fig_links_on_loops.png", 0.5, 1.3, 4.6)
text(s, "note", 5.6, 1.4, 7.4, 5.6, [
    [("On a loop: ", True), ("the peak is within 5 kb of one loop anchor and the gene start within 5 kb of the other.", False)],
    [("Random: ", True), ("the same peaks moved to random positions at the same distance from the gene.", False)],
    [("Loops: ", True), ("130,668, median span 310 kb, shortest 35 kb. Most loops are longer than our 100 kb window, "
                        "and no link under 20 kb can sit on one.", False)],
    [("Not independent: ", True), ("the loops are called from the same Hi-C map that supplies the contact values, "
                                  "so the excess over random is not independent support.", False)],
    [("Knockdowns: ", True), ("loop-supported links > 20 kb match the knockdowns no better than the other links (0.94 to 1.02).", False)],
], 14, color=INK, space=10)
notes(s, "Loop calls: WT HEK293T Hi-C (GSE216399) loop set, 130,668 loops. Percentages are of links > 20 kb. " + SRC)
new.append(s)

# move the new slides to the top, in order, and renumber slide parts
lst = prs.slides._sldIdLst
ids = list(lst)[-len(new):]
for k, el in enumerate(ids):
    lst.remove(el)
    lst.insert(k, el)
prs.part.rename_slide_parts([el.rId for el in lst])
prs.save(str(DECK))
print("added", len(new), "slides at top; deck now", len(prs.slides), "slides")
