"""Add the per-TF fold-change box plots (contact >= 1.5x typical rule, controls labelled) to the
12/20/26 linkage section of the local deck, right after the outcomes slide. Edits the deck in place.

The figure is used exactly as made (no redraw): the 3 x 7 grid is cut between panel rows into
rows 1-2, 3-4, 5-6 and 7 (4 slides); the figure's own legend is cropped from row 7 and repeated
on slides 1-3. Usage: python3 build_box_slides.py "<deck.pptx>"
"""
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DECK = Path(sys.argv[1])
TAG = "LINK1220BOX"
SRC = HERE / "boxes_contact1.5_controls_labelled_source.png"
ORIG = ("fold_change_boxes_one_plot_per_TF_with_all_genes_box_controls_labelled_contact_at_least_1.5_times_typical_"
        "binding_times_H3K27ac_or_H3K27me3_100kb_chip_recalled_with_imputed_q005_peaks.png (project Library, regulome_stage1)")
INK, GREY = RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59)
PX_PER_IN = 298  # same scale on every slide

# panel-row cuts in source pixels (found from the white gaps between rows)
CUTS = [("rows1_2", 362, 2187, "All 19 TFs pooled, EZH2, MLX, WIZ, ZNF644, MBD3"),
        ("rows3_4", 2187, 4039, "PCGF6, ZNF143, ZIC2, SETDB1, RELA, CTCF"),
        ("rows5_6", 4039, 5892, "ZNF282, HP1, FOXK1, RBPJ, ZNF777, ZBTB7A"),
        ("row7", 5892, 6836, "ZNF768, MAZ")]
im = Image.open(SRC).convert("RGB")
W = im.size[0]
for k, a, b, _ in CUTS:
    im.crop((0, a, W, b)).save(HERE / f"boxes_{k}.png")
im.crop((2120, 5960, W, 6520)).save(HERE / "boxes_legend.png")

prs = Presentation(str(DECK))
if any(TAG in sh.name for s in prs.slides for sh in s.shapes):
    sys.exit("box slides already in the deck; nothing done")
anchor = next(i for i, s in enumerate(prs.slides)
              if any(sh.name == "LINK1220-title" and "current outcomes" in sh.text_frame.text for sh in s.shapes))
L_BODY = next(l for l in prs.slide_layouts if l.name == "Title and Content")


def text(slide, name, x, y, w, h, lines, size, color=INK, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = f"{TAG}-{name}"
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.name, r.font.bold = Pt(size), "Cambria", bold
        r.font.color.rgb = color


NOTE = ("Each pair of boxes: linked genes after knockdown of that TF (KD, dark box) next to the same genes in "
        "non-targeting control cells (Ctl, light box; draw 1 of 20). Grey pair = all tested genes, for reference. "
        "Under each pair: CV after knockdown and in control cells (CV = SD / mean), number of genes and peaks. "
        "Fold change against the control mean, log scale, own y range per plot. Rule: binding x H3K27ac "
        "(H3K27me3 for EZH2, PCGF6, SETDB1, HP1 shown here), own peaks, all peaks, share >= 0.02 within 100 kb, "
        "Hi-C contact at least 1.5x typical. Figure used as made, cut between panel rows (rows 1-2, 3-4, 5-6, 7); "
        "the legend on parts 1-3 is cropped from the same figure. Source: " + ORIG)

new = []
for n, (k, a, b, tfs) in enumerate(CUTS, 1):
    s = prs.slides.add_slide(L_BODY)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    text(s, "title", 0.17, 0.12, 12.9, 0.57, [f"Regulome- linkage \u00b7 fold-change boxes per TF ({n} of 4)"], 28, bold=True)
    text(s, "subtitle", 0.33, 0.68, 12.69, 0.4, [tfs + "; links with Hi-C contact \u2265 1.5\u00d7 typical, within 100 kb"], 15, color=GREY)
    h_in = (b - a) / PX_PER_IN
    pic = s.shapes.add_picture(str(HERE / f"boxes_{k}.png"), Inches(0.25), Inches(1.15), height=Inches(h_in))
    pic.name = f"{TAG}-boxes-{k}"
    if k != "row7":
        lg = s.shapes.add_picture(str(HERE / "boxes_legend.png"), Inches(10.25), Inches(1.4), width=Inches(2.55))
        lg.name = f"{TAG}-legend"
        ny = 3.45
    else:
        ny = 4.55
    text(s, "note", 10.2 if k != "row7" else 0.3, ny, 2.9 if k != "row7" else 9.6, 3.5, [
        "KD = linked genes after knockdown; Ctl = the same genes in control cells. Grey pair = all tested genes.",
        "CV = SD / mean. Fold change vs control mean, log scale, own y range per plot.",
    ], 11, color=GREY)
    s.notes_slide.notes_text_frame.text = NOTE
    new.append(s)

lst = prs.slides._sldIdLst
els = list(lst)[-len(new):]
for j, el in enumerate(els):
    lst.remove(el)
    lst.insert(anchor + 1 + j, el)
prs.part.rename_slide_parts([el.rId for el in lst])
prs.save(str(DECK))
print("added", len(new), "box slides after slide", anchor + 1, "; deck now", len(prs.slides))
