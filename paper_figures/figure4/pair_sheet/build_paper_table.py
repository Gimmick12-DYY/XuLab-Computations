"""Paper-facing TF-pair table (Figure 4): one command, any pair list.

    python pair_sheet/build_paper_table.py --pairs PAIRS.txt --out OUT.xlsx [--sheet "Triple-validated"] [--spacing SPACING.tsv] [--png OUT.png]

PAIRS.txt: one pair per line ("TFA-TFB", panel names; an optional second tab column gives a group label, written as a separator row).
Run on a Longleaf node (needs MEME 5.5.7 for the family / known-match Tomtom calls). Writes the workbook (README + one pair sheet, motif logos
embedded) and, with --png, a rendered preview of the pair sheet.

Sources (all read-only):
  candidates_frozen_v2/candidates_frozen_v2.tsv      best_pct, best_matrix, boltz_tier, af3_5seed_final, known
  pair_sheet/pairs.tsv                               specific de novo word pair, AF3 5-seed seeds/medians, DNA-included result
                                                     (pairs not in pairs.tsv: build_pair_sheet.top_words is run for them)
  pair_sheet/png_specific/<pair>.png                 motif logo of the specific word pair (drawn with build_pair_sheet.draw_pair if missing)
  pair_motif_composite/per_tf_raw/denovo_cmp/reps.meme + denovo_families.tsv
                                                     de novo family of each word -> number of panel TFs with a word in that family
  pair_motif_composite/db/known.meme                 best known motif match of each word (Tomtom, Pearson, min overlap 5)
  --spacing (Yutian's pair_motif_lookup_candidates_with_spacing_fullrun.tsv)
                                                     spacing columns; blank where the table has no spacing hit for a pair
"""
import argparse
import textwrap
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
CS = Path("/work/users/d/y/dyy12/XuLab/complex_screen")
PM = CS / "pair_motif_composite"
DEFAULT_SPACING = HERE / "inputs/pair_motif_lookup_candidates_with_spacing_fullrun.tsv"

COLS = ["TF A", "TF B", "Tier", "Top correlation percentile", "Matrix of top percentile", "Shared de novo word TF A", "Shared de novo word TF B",
        "Panel TFs sharing the word (A / B)", "Motif logo", "Spacing status", "Spacing orientation", "Spacing gap (bp)", "Spacing fold",
        "AF3 seeds strong (of 5)", "AF3 median ipTM", "AF3 median ipSAE", "Boltz tier", "DNA-included AF3", "Known or novel",
        "Best known match (word A | word B)", "Tomtom q of best known match (A | B)"]

DEFS = {
    "TF A, TF B": "the two panel TFs (panel names; ZUFSP = ZUP1).",
    "Tier": "AF3 5-seed tier of the pair: strong = at least 3 of 5 seeds with ipSAE >= 0.3 and ipTM >= 0.4; weak = not strong and max ipSAE >= 0.1.",
    "Top correlation percentile": "highest percentile of the TF-TF Pearson r over the five ChromHMM element-set matrices (HEK293T single-cell binding).",
    "Matrix of top percentile": "which element-set matrix gave that percentile: all elements, no quiescent, TSS, enhancer (incl. bivalent), repressive.",
    "Shared de novo word TF A / B": "the most similar pair of HOMER de novo words (lowest Tomtom q <= 0.05, Pearson, min overlap 5), one found in each TF's own sites, "
                                    "restricted to words whose de novo family is found in <= 10 of the 79 panel TFs (non-GC-repetitive). TF B's word as found (its own strand).",
    "Panel TFs sharing the word (A / B)": "how many of the 79 panel TFs have a de novo word in the same family as word A / word B (family = Tomtom q <= 0.05 to a family representative).",
    "Motif logo": "the two words, TF A above TF B, drawn in the Tomtom alignment; Tomtom q of the word pair at the bottom.",
    "Spacing status / orientation / gap / fold": "from Yutian's spacing scan (pair_motif_lookup_candidates_with_spacing_fullrun.tsv): the best arrangement per pair "
                                                 "(supported_replicated first, then the lowest q). Blank = no spacing hit for the pair in that table (it currently covers 114 pairs).",
    "AF3 seeds strong (of 5)": "AF3 3.0.1 protein-only, seeds 1-5: seeds whose ipSAE >= 0.3 and ipTM >= 0.4.",
    "AF3 median ipTM / ipSAE": "median over the 5 seeds of each seed's ipTM / ipSAE.",
    "Boltz tier": "Boltz-2 screen (1 seed x 5 samples): strong = ipSAE_max >= 0.3 and ipTM_top >= 0.4; weak = ipSAE_max >= 0.1; none otherwise.",
    "DNA-included AF3": "AF3 with a 24-bp duplex carrying one TF's motif (2026-11-11 test): SURVIVES / DISPLACED / UNINFORMATIVE, with the DNA-carrying TF; not tested if absent.",
    "Known or novel": "known = curated known pair, STRING physical >= 0.7, CAP-SELEX called (Xie et al. 2025), STAG2-class, or NEUROD4; novel otherwise.",
    "Best known match / Tomtom q": "best match of each de novo word in the known-motif database (Tomtom, Pearson, min overlap 5). For reference only: the words are de novo and need not match a known motif.",
}


def spacing_table(path):
    if not path or not Path(path).exists():
        return {}
    d = pd.read_csv(path, sep="\t")
    d = d[d.spacing_status.notna()]
    out = {}
    rank = {"supported_replicated": 0, "candidate": 1, "not_replicated": 2, "candidate_satellite_like": 3, "flagged_artefact": 4}
    for pair, g in d.groupby("pair"):
        arr = g[g.row_type == "spacing_arrangement"].copy()
        if len(arr):
            arr["r"] = arr.spacing_status.map(rank).fillna(9)
            b = arr.sort_values(["r", "spacing_q"]).iloc[0]
            out[pair] = dict(status=b.spacing_status, orientation=b.spacing_orientation, gap=b.spacing_gap, fold=b.spacing_fold)
        else:  # motif rows only: arrangement string "FAMILY:orientation:gap (status)"
            g = g.assign(r=g.spacing_status.map(rank).fillna(9)).sort_values(["r", "spacing_best_fold"], ascending=[True, False])
            b = g.iloc[0]
            first = str(b.spacing_arrangements).split(";")[0].split("(")[0].strip().split(":")
            out[pair] = dict(status=b.spacing_status, orientation=first[1] if len(first) > 2 else "", gap=float(first[2]) if len(first) > 2 else np.nan,
                             fold=b.spacing_best_fold)
    return out


def tomtom_best(motifs, target, tmp, tag):
    from prepare_denovo_words import meme, sh
    (tmp / f"{tag}.meme").write_text(meme(motifs))
    txt = sh(f"module load meme/5.5.7 >/dev/null 2>&1; tomtom -no-ssc -verbosity 1 -text -min-overlap 5 -dist pearson -thresh 0.05 {tmp}/{tag}.meme {target}")
    t = pd.read_csv(io.StringIO(txt), sep="\t", comment="#")
    if not len(t):
        return {}
    t = t.sort_values(["q-value", "p-value"]).drop_duplicates("Query_ID")
    return {q: (tg, qv) for q, tg, qv in zip(t.Query_ID, t.Target_ID, t["q-value"])}


def motif_names(path):
    names = {}
    for l in open(path):
        if l.startswith("MOTIF"):
            x = l.split()
            names[x[1]] = x[2] if len(x) > 2 else x[1]
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="Triple-validated")
    ap.add_argument("--spacing", default=str(DEFAULT_SPACING))
    ap.add_argument("--png", default="")
    ap.add_argument("--readme-note", default="")
    ap.add_argument("--words", default="", help="per-pair word table (denovo_funnel.py pair_denovo_motif_1198.tsv); default: pairs.tsv specific words")
    ap.add_argument("--word-prefix", default="heldout", help="column prefix in --words (heldout or discovery)")
    ap.add_argument("--matrices", default="", help="PWMs of the --words pairs (motif_matrices_denovo.tsv); default motif_matrices_specific.tsv")
    ap.add_argument("--logo-dir", default="", help="logo folder; logos missing there are drawn (build_pair_sheet.draw_pair); default png_specific")
    ap.add_argument("--funnel-lines", default="", help="text file whose lines replace the README funnel block")
    a = ap.parse_args()

    groups, order = {}, []
    for l in open(a.pairs):
        if l.strip() and not l.startswith("#"):
            x = l.rstrip("\n").split("\t")
            order.append(x[0])
            groups[x[0]] = x[1] if len(x) > 1 else ""
    C = pd.read_csv(CS / "candidates_frozen_v2/candidates_all3081.tsv", sep="\t").set_index("pair")
    P = pd.read_csv(HERE / "pairs.tsv", sep="\t", keep_default_na=False).set_index("pair")
    M = pd.read_csv(a.matrices or HERE / "motif_matrices_specific.tsv", sep="\t")
    WD = pd.read_csv(a.words, sep="\t").set_index("pair") if a.words else None
    LOGO = Path(a.logo_dir) if a.logo_dir else HERE / "png_specific"
    LOGO.mkdir(parents=True, exist_ok=True)
    a.logo_path = LOGO
    import build_pair_sheet as BPS
    DNA = BPS.dna_map()
    FAM = pd.read_csv(PM / "per_tf_raw/denovo_families.tsv", sep="\t").set_index("family").n_tf
    SP = spacing_table(a.spacing)
    tmp = HERE / "_tmp_paper"
    tmp.mkdir(exist_ok=True)

    words = []  # (id, matrix)
    for p in order:
        g = M[M.pair == p]
        for who in ("A", "B"):
            m = g[g.tf == who].sort_values("position")
            if len(m):
                words.append((f"{p}|{who}", m[["A", "C", "G", "T"]].values))
    fam = tomtom_best(words, PM / "per_tf_raw/denovo_cmp/reps.meme", tmp, "fam")
    known = tomtom_best(words, PM / "db/known.meme", tmp, "known")
    kname = motif_names(PM / "db/known.meme")

    rows = []
    for p in order:
        c, r = C.loc[p], (P.loc[p] if p in P.index else None)
        if WD is not None:   # words, family counts and AF3 values from the given word table / AF3 score files, not pairs.tsv
            w, x = WD.loc[p], a.word_prefix
            wa, wb = w.get(f"{x}_word_A", ""), w.get(f"{x}_word_B", "")
            wa, wb = ("" if pd.isna(wa) else wa), ("" if pd.isna(wb) else wb)
            ns, mi, mp = BPS.af3_seeds(p)
            r = pd.Series(dict(specific_motif_A=wa, specific_motif_B=wb, af3_seeds_strong="" if pd.isna(ns) else ns, af3_median_iptm="" if pd.isna(mi) else mi,
                               af3_median_ipsae="" if pd.isna(mp) else mp, dna_included=DNA.get(frozenset((c.tf_a, c.tf_b)), "not tested")))
            g = M[M.pair == p]
            png = LOGO / f"{p}.png"
            if wa and not png.exists() and len(g):
                ma = dict(cons=wa, M=g[g.tf == "A"].sort_values("position")[["A", "C", "G", "T"]].values)
                mb = dict(cons=wb, M=g[g.tf == "B"].sort_values("position")[["A", "C", "G", "T"]].values)
                BPS.draw_pair(dict(pair=p, tf_A=c.tf_a, tf_B=c.tf_b, category="novel AF3 " + str(c.af3_5seed_final), q=float(w[f"{x}_q"])), ma, mb,
                              w[f"{x}_orientation"], png, q_col="q")
        sp = SP.get(p, {})
        nf = lambda w: (int(FAM.get(int(fam[w][0].replace("fam", "")), 0)) if w in fam else 0)
        kn = lambda w: (kname.get(known[w][0], known[w][0]) if w in known else "none")
        kq = lambda w: (f"{known[w][1]:.2g}" if w in known else "")
        rows.append({
            "group": groups[p], "pair": p,
            "TF A": c.tf_a, "TF B": c.tf_b, "Tier": c.af3_5seed_final, "Top correlation percentile": round(float(c.best_pct), 4),
            "Matrix of top percentile": c.best_matrix,
            "Shared de novo word TF A": r.specific_motif_A if r is not None else "", "Shared de novo word TF B": r.specific_motif_B if r is not None else "",
            "Panel TFs sharing the word (A / B)": (f"{int(WD.loc[p, a.word_prefix + '_family_n_tf_A'])} / {int(WD.loc[p, a.word_prefix + '_family_n_tf_B'])}"
                                                   if WD is not None and r.specific_motif_A else ("" if WD is not None else f"{nf(p + '|A')} / {nf(p + '|B')}")),
            "Motif logo": "",
            "Spacing status": sp.get("status", ""), "Spacing orientation": sp.get("orientation", ""),
            "Spacing gap (bp)": "" if pd.isna(sp.get("gap", np.nan)) else int(sp["gap"]),
            "Spacing fold": "" if pd.isna(sp.get("fold", np.nan)) else round(float(sp["fold"]), 2),
            "AF3 seeds strong (of 5)": int(float(r.af3_seeds_strong)) if r is not None and r.af3_seeds_strong != "" else "",
            "AF3 median ipTM": round(float(r.af3_median_iptm), 2) if r is not None and r.af3_median_iptm != "" else "",
            "AF3 median ipSAE": round(float(r.af3_median_ipsae), 2) if r is not None and r.af3_median_ipsae != "" else "",
            "Boltz tier": c.boltz_tier, "DNA-included AF3": r.dna_included if r is not None else "not tested",
            "Known or novel": "known" if str(c.known) == "True" else "novel",
            "Best known match (word A | word B)": f"{kn(p + '|A')} | {kn(p + '|B')}",
            "Tomtom q of best known match (A | B)": f"{kq(p + '|A')} | {kq(p + '|B')}",
        })
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    R = pd.DataFrame(rows)
    write_xlsx(R, a)
    if a.png:
        render_png(R, a.png, a.logo_path)
    print(R[COLS[:8] + COLS[9:]].to_string(index=False))


def write_xlsx(R, a):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "README"
    lines = [("TF-pair table, Figure 4 (HEK293T)", True), ("", False)]
    if a.readme_note:
        lines += [(a.readme_note, False), ("", False)]
    if a.funnel_lines:
        lines += [("Funnel", True)] + [(l.rstrip("\n"), False) for l in open(a.funnel_lines) if l.strip()]
    if not a.funnel_lines:
        lines += [("Funnel", True),
              ("3,081 panel TF pairs (79 TFs)", False),
              ("-> 1,198 candidates: top correlation percentile >= 0.75 over the five element-set matrices, known pairs removed (candidates_frozen_v2)", False),
              ("-> 671 with a shared specific motif: a motif at p <= 0.05 in both TFs on both chromosome halves (HOMER known + 2,528-motif DB), "
               "generic / Tn5-flagged motifs and Codebook artifact matches removed", False),
              ("-> AF3 5-seed run on 65 of the 1,198 (only pairs >= 0.60 were run): 19 strong, 45 weak, 1 none", False),
              ("-> 15 triple-validated at strong = correlation + shared motif + AF3 strong (39 with AF3 strong or weak)", False),
              ("Boltz-2 (annotation, not a gate): 69 of the 1,198 hit (23 strong + 46 weak); 2 of the 15 triple-validated pairs are Boltz weak, none Boltz strong.", False)]
    lines += [("", False), ("Cutoffs", True),
              ("Correlation: top percentile >= 0.75.", False),
              ("Shared motif: p <= 0.05 in both TFs, both chromosome halves; specific = not generic / Tn5-flagged, no Codebook artifact match (Tomtom q <= 0.05).", False),
              ("AF3 5-seed: strong = at least 3 of 5 seeds with ipSAE >= 0.3 and ipTM >= 0.4; weak = not strong and max ipSAE >= 0.1.", False),
              ("Boltz-2: strong = ipSAE_max >= 0.3 and ipTM_top >= 0.4; weak = ipSAE_max >= 0.1.", False),
              ("De novo words: HOMER de novo per TF, fold >= 1.5 and p <= 1e-10; shared = Tomtom q <= 0.05; specific = family in <= 10 of 79 TFs.", False),
              ("", False), ("Columns", True)]
    lines += [(f"{k}: {v}", False) for k, v in DEFS.items()]
    for i, (t, b) in enumerate(lines, 1):
        ws0.cell(i, 1, t).font = Font(name="Arial", bold=b, size=11 if b else 10)
    ws0.column_dimensions["A"].width = 160

    ws = wb.create_sheet(a.sheet)
    head = PatternFill("solid", fgColor="DDDDDD")
    for j, c in enumerate(COLS, 1):
        x = ws.cell(1, j, c)
        x.font, x.fill, x.alignment = Font(name="Arial", bold=True, size=10), head, Alignment(wrap_text=True, vertical="center", horizontal="center")
    ws.row_dimensions[1].height = 45
    li = COLS.index("Motif logo") + 1
    i, last = 2, None
    for r in R.to_dict("records"):
        if r["group"] and r["group"] != last:
            ws.cell(i, 1, r["group"]).font = Font(name="Arial", bold=True, italic=True, size=10)
            i += 1
        last = r["group"]
        for j, c in enumerate(COLS, 1):
            x = ws.cell(i, j, r[c])
            x.font, x.alignment = Font(name="Arial", size=10), Alignment(vertical="center", horizontal="center", wrap_text=True)
        png = a.logo_path / f"{r['pair']}.png"
        if png.exists():
            im = XLImage(str(png))
            im.width, im.height = 177, 141
            ws.add_image(im, ws.cell(i, li).coordinate)
        ws.row_dimensions[i].height = 108
        i += 1
    widths = dict(zip(COLS, [9, 9, 8, 12, 12, 16, 16, 12, 26, 14, 12, 9, 9, 10, 9, 9, 9, 22, 9, 30, 16]))
    from openpyxl.utils import get_column_letter
    for j, c in enumerate(COLS, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths[c]
    ws.freeze_panes = "C2"
    wb.save(a.out)


def render_png(R, out, logo_dir=HERE / "png_specific"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    show = [c for c in COLS]
    w = [0.9, 0.9, 0.7, 1.0, 1.0, 1.25, 1.25, 0.9, 2.0, 1.4, 1.0, 0.7, 0.7, 0.8, 0.8, 0.8, 0.7, 1.9, 0.7, 2.6, 1.4]
    x = np.concatenate([[0], np.cumsum(w)])
    n = len(R)
    rh, hh = 1.0, 0.9
    fig = plt.figure(figsize=(x[-1] * 0.95, (n * rh + hh) * 0.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, x[-1]); ax.set_ylim(-(n * rh + hh), 0); ax.axis("off")
    for j, c in enumerate(show):
        ax.add_patch(plt.Rectangle((x[j], -hh), w[j], hh, color="#dddddd"))
        ax.text(x[j] + w[j] / 2, -hh / 2, textwrap.fill(c, max(8, int(w[j] * 13))), ha="center", va="center", fontsize=7.5, fontweight="bold")
    for i, r in enumerate(R.to_dict("records")):
        y0 = -hh - (i + 1) * rh
        if i % 2:
            ax.add_patch(plt.Rectangle((0, y0), x[-1], rh, color="#f6f6f6"))
        for j, c in enumerate(show):
            if c == "Motif logo":
                png = logo_dir / f"{r['pair']}.png"
                if png.exists():
                    ax.imshow(mpimg.imread(png), extent=(x[j] + 0.05, x[j] + w[j] - 0.05, y0 + 0.03, y0 + rh - 0.03), aspect="auto", zorder=3)
                continue
            v = str(r[c]).replace(" | ", "\n").replace(" (DNA on", "\n(DNA on")
            ax.text(x[j] + w[j] / 2, y0 + rh / 2, v, ha="center", va="center", fontsize=7.5)
    ax.set_aspect("auto")
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main()
