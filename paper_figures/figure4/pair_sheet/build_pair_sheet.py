"""Figure 4 pair sheet: one row per pair for the 19 AF3-strong novel candidates (candidates_frozen_v2, best_pct >= .75, af3_5seed_final == strong)
plus the CAP-SELEX known pairs with best_pct >= .75 (known_reason contains CAPSELEX_called), and one PNG per pair with the top shared de novo
motif from each TF's own sites, TF A above TF B.

Columns of pairs.tsv
  pair, tf_A, tf_B, category           novel_AF3_strong, or known_CAP-SELEX (<CAP-SELEX call>)
  best_pct, best_matrix                highest TF-TF Pearson percentile over the five ChromHMM element-set matrices, and which matrix
  top_motif_A, top_motif_B, top_motif_tomtom_q, top_motif_shared, top_motif_family_TFs_A/B
                                       top shared motif = the most similar pair of HOMER de novo words (lowest Tomtom q; Pearson, min overlap 5),
                                       one word found in each TF's own sites with no source motif (pair_motif_composite/per_tf_raw: top 5,000
                                       lab summits in union ATAC, odd chromosomes, matched open-chromatin background, lengths 8/10/12; words kept
                                       if fold >= 1.5 and HOMER p <= 1e-10). shared = Tomtom q <= 0.05. family_TFs = how many of the 79 TFs have a
                                       de novo word in the same family (per_tf_raw/denovo_families.tsv; > 10 = generic; 0 = no family match).
  specific_motif_A/B, specific_motif_tomtom_q
                                       the same, restricted to words whose families are found in <= 10 TFs (blank if none at q <= 0.05)
  af3_tier                             AF3 5-seed final tier (af3_corr060_20261104/rescore_5seed/tiers_5seed.tsv via candidates_frozen_v2)
  af3_seeds_strong, af3_median_iptm, af3_median_ipsae
                                       median over the 5 seeds of each seed's ipTM / ipSAE (af3_corr060_20261104/scores_s5)
  dna_included                         DNA-included AF3 outcome (af3_dna_included_20261111/results.tsv: SURVIVES / DISPLACED / UNINFORMATIVE),
                                       with the DNA-carrying TF; "not tested" if the pair was not in that test

  (FOXK1-MLX and HOXD10-SREBF2 were run at 5 seeds on 2026-12-01, job 11588731; tier by the rescore.py rule)

Run on a Longleaf compute node (needs MEME 5.5.7):  python pair_sheet/build_pair_sheet.py   (--af3-only: refresh AF3 columns only)
Writes pair_sheet/pairs.tsv, pair_sheet/pairs.xlsx, pair_sheet/png/<pair>.png, pair_sheet/motif_matrices.tsv
--specific: same PNGs for the specific word pair (specific_motif_A/B, q = specific_motif_tomtom_q) of every pair in pairs.tsv,
            written to pair_sheet/png_specific/<pair>.png and pair_sheet/motif_matrices_specific.tsv (pairs.tsv unchanged)
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG4 = HERE.parent
sys.path.insert(0, str(FIG4))
sys.path.insert(0, str(FIG4 / "panels"))
sys.path.insert(0, str(FIG4.parent))
from prepare_denovo_words import denovo, meme, sh  # noqa: E402
from c_denovo_words import COMP, align, draw_logo  # noqa: E402
from common import style  # noqa: E402

CS = Path("/work/users/d/y/dyy12/XuLab/complex_screen")
PM = CS / "pair_motif_composite"
AF3_NAME = {"ZUFSP": "ZUP1"}          # AF3 / DNA-included runs use the current gene symbol ZUP1 for the panel's ZUFSP


def af3_file(pair):
    return CS / "af3_corr060_20261104/scores_s5" / ("_".join(AF3_NAME.get(g, g) for g in pair.split("-")) + ".tsv")


def dna_map():
    dna = pd.read_csv(CS / "af3_dna_included_20261111/results.tsv", sep="\t")
    inv = {v: k for k, v in AF3_NAME.items()}
    return {frozenset(inv.get(g, g) for g in p.split("_")): f"{o} (DNA on {inv.get(t, t)})" for p, o, t in zip(dna.pair, dna.outcome, dna.tf)}


def af3_seeds(pair):
    f = af3_file(pair)
    if not f.exists():
        return np.nan, np.nan, np.nan
    last = f.read_text().strip().split("\n")[-1].split("\t")[-1]          # "1:0.33/0.10 weak; 2:..."
    seeds = [s.strip().split(":")[1].split() for s in last.split(";")]
    iptm = [float(s[0].split("/")[0]) for s in seeds]
    ipsae = [float(s[0].split("/")[1]) for s in seeds]
    return sum(s[1] == "strong" for s in seeds), float(np.median(iptm)), float(np.median(ipsae))


def af3_tier(pair, listed):
    """Final 5-seed tier from candidates_frozen_v2; for pairs run after the freeze (listed not_run), the same rule as rescore_5seed/rescore.py:
    strong = >= 3 of 5 seeds strong, weak = not strong and max ipSAE >= 0.1, else none."""
    f = af3_file(pair)
    if listed != "not_run" or not f.exists():
        return listed
    x = f.read_text().rstrip("\n").split("\n")[-1].split("\t")
    return "strong" if int(x[5]) >= 3 else ("weak" if float(x[2]) >= .1 else "none")


def refresh_af3():
    """python build_pair_sheet.py --af3-only : update only the AF3 columns of pairs.tsv/xlsx (motif columns and PNGs unchanged)."""
    R = pd.read_csv(HERE / "pairs.tsv", sep="\t")
    C = pd.read_csv(CS / "candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t").set_index("pair")
    dnamap = dna_map()
    for i, r in R.iterrows():
        R.loc[i, "dna_included"] = dnamap.get(frozenset((r.tf_A, r.tf_B)), "not tested")
        ns, mi, mp = af3_seeds(r.pair)
        R.loc[i, ["af3_tier", "af3_seeds_strong", "af3_median_iptm", "af3_median_ipsae"]] = [af3_tier(r.pair, C.loc[r.pair, "af3_5seed_final"]), ns, mi, mp]
    R.to_csv(HERE / "pairs.tsv", sep="\t", index=False)
    M = pd.read_csv(HERE / "motif_matrices.tsv", sep="\t")
    with pd.ExcelWriter(HERE / "pairs.xlsx") as x:
        R.to_excel(x, sheet_name="pairs", index=False)
        M.to_excel(x, sheet_name="motif_matrices", index=False)
    print(R[["pair", "category", "af3_tier", "af3_seeds_strong", "af3_median_iptm", "af3_median_ipsae", "dna_included"]].to_string(index=False))


def top_words(a, b, tmp, FAM):
    A, B = denovo(a), denovo(b)
    if not A or not B:
        return None
    (tmp / "a.meme").write_text(meme([(m["id"], m["M"]) for m in A]))
    (tmp / "b.meme").write_text(meme([(m["id"], m["M"]) for m in B]))
    txt = sh(f"module load meme/5.5.7 >/dev/null 2>&1; tomtom -no-ssc -verbosity 1 -text -min-overlap 5 -dist pearson -thresh 1 -evalue {tmp}/a.meme {tmp}/b.meme")
    d = pd.read_csv(io.StringIO(txt), sep="\t", comment="#").sort_values(["q-value", "p-value"])
    fam = {}
    for who in ("a", "b"):
        tt = sh(f"module load meme/5.5.7 >/dev/null 2>&1; tomtom -no-ssc -verbosity 1 -text -min-overlap 5 -dist pearson -thresh 0.05 {tmp}/{who}.meme {PM}/per_tf_raw/denovo_cmp/reps.meme")
        t2 = pd.read_csv(io.StringIO(tt), sep="\t", comment="#")
        if len(t2):
            t2 = t2.sort_values("q-value").drop_duplicates("Query_ID")
            for q, tg in zip(t2.Query_ID, t2.Target_ID):
                fam[q] = int(FAM.set_index("family").n_tf.get(int(tg.replace("fam", "")), 0))
    Ai, Bi = {m["id"]: m for m in A}, {m["id"]: m for m in B}
    top = d.iloc[0]
    spec = d[(d["q-value"] <= 0.05) & d.Query_ID.map(lambda x: fam.get(x, 0) <= 10) & d.Target_ID.map(lambda x: fam.get(x, 0) <= 10)]
    spec = spec.iloc[0] if len(spec) else None
    return Ai[top.Query_ID], Bi[top.Target_ID], top, fam, (None if spec is None else (Ai[spec.Query_ID], Bi[spec.Target_ID], spec)), len(A), len(B)


def draw_pair(row, ma, mb, orientation, out, q_col="top_motif_tomtom_q"):
    style.use(base_pt=7.0, small_pt=7.0)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    bold = font_manager.FontProperties(family="Arial", weight="bold")
    MA, MB = ma["M"] / ma["M"].sum(1, keepdims=True), mb["M"] / mb["M"].sum(1, keepdims=True)
    MB, shift = align(MA, MB, orientation)
    word_b = mb["cons"].translate(COMP)[::-1] if orientation == "-" else mb["cons"]
    lo = min(0, shift)
    starts, width = (-lo, shift - lo), max(len(MA) - lo, shift + len(MB) - lo)
    fig = plt.figure(figsize=(60 * style.MM, 48 * style.MM))
    gs = fig.add_gridspec(2, 1, left=0.24, right=0.97, top=0.78, bottom=0.14, hspace=0.55)
    axes = [fig.add_subplot(gs[k]) for k in range(2)]
    for k, (tf, word, M) in enumerate(zip((row["tf_A"], row["tf_B"]), (ma["cons"], word_b), (MA, MB))):
        draw_logo(axes[k], M, bold, width, starts[k])
        axes[k].set_ylabel(tf, rotation=0, ha="right", va="center", labelpad=2)
        axes[k].set_title(word, pad=1)
    q = row[q_col]
    axes[1].text(0.5, -0.12, f"Tomtom q = {q:.1g}" + ("" if q <= 0.05 else " (not shared)"), transform=axes[1].transAxes, ha="center", va="top")
    fig.text(0.5, 0.97, row["pair"], ha="center", va="top", fontweight="bold")
    fig.text(0.5, 0.89, row["category"].replace("_", " "), ha="center", va="top")
    fig.savefig(out, dpi=300)
    plt.close(fig)


def draw_missing(row, note, out):
    style.use(base_pt=7.0, small_pt=7.0)
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(60 * style.MM, 48 * style.MM))
    fig.text(0.5, 0.97, row["pair"], ha="center", va="top", fontweight="bold")
    fig.text(0.5, 0.89, row["category"].replace("_", " "), ha="center", va="top")
    fig.text(0.5, 0.5, note.replace(": ", ":\n").replace(", below", ",\nbelow"), ha="center", va="center")
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    C = pd.read_csv(CS / "candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t")
    nov = C[C.candidate & (C.af3_5seed_final == "strong")].assign(category="novel_AF3_strong")
    cap = C[C.known_reason.fillna("").str.contains("CAPSELEX_called")].copy()
    calls = pd.read_csv(CS / "cap_selex/panel_pairs_capselex.tsv", sep="\t")
    callmap = {frozenset((r.tf_a, r.tf_b)): r.call for r in calls.itertuples()}
    cap["category"] = [f"known_CAP-SELEX ({callmap.get(frozenset((r.tf_a, r.tf_b)), 'called')})" for r in cap.itertuples()]
    P = pd.concat([nov, cap]).sort_values(["category", "best_pct"], ascending=[False, False])
    dnamap = dna_map()
    FAM = pd.read_csv(PM / "per_tf_raw/denovo_families.tsv", sep="\t")
    global POOLS
    POOLS = pd.read_csv(PM / "per_tf_raw/tf_pools.tsv", sep="\t").set_index("tf")
    tmp = HERE / "_tmp"
    tmp.mkdir(exist_ok=True)
    (HERE / "png").mkdir(exist_ok=True)
    rows, mats = [], []
    for r in P.itertuples():
        tw = top_words(r.tf_a, r.tf_b, tmp, FAM)
        ns, mi, mp = af3_seeds(r.pair)
        base = dict(pair=r.pair, tf_A=r.tf_a, tf_B=r.tf_b, category=r.category, best_pct=r.best_pct, best_matrix=r.best_matrix,
                    af3_tier=af3_tier(r.pair, r.af3_5seed_final), af3_seeds_strong=ns, af3_median_iptm=mi, af3_median_ipsae=mp,
                    dna_included=dnamap.get(frozenset((r.tf_a, r.tf_b)), "not tested"))
        if tw is None:
            miss = [t for t in (r.tf_a, r.tf_b) if not (PM / "per_tf_raw/results" / t).exists()]
            n = {t: int(POOLS.disc_fg.get(t, 0)) for t in miss}
            note = "; ".join(f"no de novo run for {t}: {n[t]} discovery sites, below the preset 300-site minimum" for t in miss)
            rows.append({**base, "top_motif_A": "not run", "top_motif_B": "not run", "note": note})
            draw_missing(base, note, HERE / "png" / f"{r.pair}.png")
            continue
        ma, mb, top, fam, spec, nA, nB = tw
        row = dict(pair=r.pair, tf_A=r.tf_a, tf_B=r.tf_b, category=r.category, best_pct=r.best_pct, best_matrix=r.best_matrix,
                   top_motif_A=ma["cons"], top_motif_B=mb["cons"], top_motif_tomtom_q=float(top["q-value"]),
                   top_motif_shared=bool(top["q-value"] <= 0.05), top_motif_orientation=top.Orientation, top_motif_offset=int(top.Optimal_offset),
                   top_motif_family_TFs_A=fam.get(top.Query_ID, 0), top_motif_family_TFs_B=fam.get(top.Target_ID, 0),
                   top_motif_A_log10p=round(ma["log10p"], 1), top_motif_A_fold=round(ma["fold"], 2),
                   top_motif_B_log10p=round(mb["log10p"], 1), top_motif_B_fold=round(mb["fold"], 2),
                   specific_motif_A=spec[0]["cons"] if spec else "", specific_motif_B=spec[1]["cons"] if spec else "",
                   specific_motif_tomtom_q=float(spec[2]["q-value"]) if spec else np.nan,
                   n_denovo_words_A=nA, n_denovo_words_B=nB,
                   af3_tier=af3_tier(r.pair, r.af3_5seed_final), af3_seeds_strong=ns, af3_median_iptm=mi, af3_median_ipsae=mp,
                   dna_included=dnamap.get(frozenset((r.tf_a, r.tf_b)), "not tested"), note="")
        rows.append(row)
        for who, m in (("A", ma), ("B", mb)):
            for i, v in enumerate(m["M"]):
                mats.append(dict(pair=r.pair, tf=who, word=m["cons"], position=i + 1, A=v[0], C=v[1], G=v[2], T=v[3]))
        draw_pair(row, ma, mb, top.Orientation, HERE / "png" / f"{r.pair}.png")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "pairs.tsv", sep="\t", index=False)
    pd.DataFrame(mats).to_csv(HERE / "motif_matrices.tsv", sep="\t", index=False)
    with pd.ExcelWriter(HERE / "pairs.xlsx") as x:
        R.to_excel(x, sheet_name="pairs", index=False)
        pd.DataFrame(mats).to_excel(x, sheet_name="motif_matrices", index=False)
    pd.set_option("display.width", 250)
    print(R[["pair", "category", "best_pct", "best_matrix", "top_motif_A", "top_motif_B", "top_motif_tomtom_q", "top_motif_family_TFs_A",
             "specific_motif_A", "specific_motif_B", "specific_motif_tomtom_q", "af3_tier", "af3_median_iptm", "af3_median_ipsae", "dna_included"]].to_string(index=False))


def specific():
    """python build_pair_sheet.py --specific : logos of the specific word pair for every pair in pairs.tsv (same layout as png/)."""
    R = pd.read_csv(HERE / "pairs.tsv", sep="\t", keep_default_na=False)
    FAM = pd.read_csv(PM / "per_tf_raw/denovo_families.tsv", sep="\t")
    tmp = HERE / "_tmp_specific"
    tmp.mkdir(exist_ok=True)
    out = HERE / "png_specific"
    out.mkdir(exist_ok=True)
    mats = []
    for r in R.to_dict("records"):
        if r["note"]:
            draw_missing(r, r["note"], out / f"{r['pair']}.png")
            continue
        tw = top_words(r["tf_A"], r["tf_B"], tmp, FAM)
        ma, mb, spec = tw[4]
        assert (ma["cons"], mb["cons"]) == (r["specific_motif_A"], r["specific_motif_B"]), (r["pair"], ma["cons"], mb["cons"])
        r["specific_motif_tomtom_q"] = float(r["specific_motif_tomtom_q"])
        for who, m in (("A", ma), ("B", mb)):
            for i, v in enumerate(m["M"]):
                mats.append(dict(pair=r["pair"], tf=who, word=m["cons"], position=i + 1, A=v[0], C=v[1], G=v[2], T=v[3]))
        draw_pair(r, ma, mb, spec.Orientation, out / f"{r['pair']}.png", q_col="specific_motif_tomtom_q")
        print(r["pair"], ma["cons"], mb["cons"], spec.Orientation, r["specific_motif_tomtom_q"], flush=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    pd.DataFrame(mats).to_csv(HERE / "motif_matrices_specific.tsv", sep="\t", index=False)


if __name__ == "__main__":
    if "--af3-only" in sys.argv:
        refresh_af3()
    elif "--specific" in sys.argv:
        specific()
    else:
        main()
