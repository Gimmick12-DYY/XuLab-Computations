#!/usr/bin/env python3
"""Motif rows for the spacing scan, for every one of the 3,081 panel pairs (SPEC.md item 4-5).

Input is the full shared-motif lookup (build_pair_motif_lookup.py over all 3,081 pairs), the same table and
per-TF motif ranking Yutian's scan read. Rules are fixed per pair and do not depend on which pairs are run:
  gate 1  BH q < 0.01 on max(p_a, p_b), BH over every row of the full 3,081-pair lookup (fixed universe)
  gate 2  rank_pct_max <= 0.25 (rank / per-TF list size, both TFs)
  known motifs only (HOMER known library, HOCOMOCO v11); de novo rows are skipped (as in her run)
  GC / panel-background families are KEPT (FIX-1: modelled by the local background and stratified null,
          not dropped); they get a gc_family label
  families = her name-cleaning rules; one matrix per (pair, family): the row with the lowest p_both
  Codebook artefact words (artifacts_drop.meme) dropped: core similarity >= 0.8 to any artefact, unless the
          family is one of the pair's own motifs (MAZ's known motif matches the GGAGGG artefact)
  order within a pair: the TFs' own motifs first, then by p_both
  redundant families collapsed: similarity >= 0.8 to a better-ordered family of the same pair
  at most MAX_FAMILIES per pair

Usage:
  python select_motifs.py --lookup LOOKUP.tsv --homer known.motifs --meme HOCOMOCOv11_full.meme \
      --artifacts artifacts_drop.meme --out motifs_all3081.tsv
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spacing_lib as sl  # noqa: E402

MAX_FAMILIES = 12
SIM_DROP = 0.8
GC_FAMILY = 0.75

NAME_RULES = [  # Yutian's scan_hpc.py (from the cleaning notebook)
    (r"^HX([A-D])(\d+)$", r"HOX\1\2"), (r"^ZN(\d+)$", r"ZNF\1"), (r"^PO(\d)F(\d)$", r"POU\1F\2"),
    (r"^NFY[ABC]?$", "NFY"), (r"^(SRBP2|SREBP2|SREBF2)$", "SREBF2"), (r"^(SRBP1|SREBP1|SREBF1)$", "SREBF1"),
    (r"^CTCFL$", "BORIS"), (r"^HIF2A$", "EPAS1"), (r"^CHOP$", "DDIT3"), (r"^P65$", "RELA"),
    (r"^AP2(A|ALPHA)$", "TFAP2A"), (r"^AP2(B|BETA)$", "TFAP2B"), (r"^AP2(C|GAMMA)$", "TFAP2C"),
    (r"^AP2(D|DELTA)$", "TFAP2D"), (r"^RBPJ\d*(EBOX)?$", "RBPJ"), (r"^CTCFSATELLITEELEMENT$", "CTCF"),
    (r"^GFYSTAF$", "ZNF143"),
]


def clean_name(raw):
    name = raw.split("_HUMAN")[0] if "_HUMAN" in raw else re.split(r"[(/|]", raw)[0]
    name = re.sub(r"^[A-Z]{2,3}\d+\.\d+_", "", name)
    name = re.sub(r"_\d+$", "", name)
    name = re.sub(r"[^A-Z0-9]", "", name.upper())
    for pat, rep in NAME_RULES:
        name = re.sub(pat, rep, name)
    return name


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookup", required=True)
    ap.add_argument("--homer", required=True)
    ap.add_argument("--meme", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    L = pd.read_csv(a.lookup, sep="\t", low_memory=False,
                    usecols=["pair", "a", "b", "set", "motif", "consensus", "p_a", "p_b", "rank_a", "rank_b",
                             "n_panel_tfs_passing", "n_tfs_in_set", "is_own_motif_a", "is_own_motif_b"])
    L["p_a"] = pd.to_numeric(L.p_a, errors="coerce")
    L["p_b"] = pd.to_numeric(L.p_b, errors="coerce")
    L["p_both"] = np.maximum(L.p_a, L.p_b)
    L["q_bh"] = bh(L.p_both.fillna(1).to_numpy())  # gate 1 over the full lookup
    size = pd.concat([L.groupby(["a", "set"]).rank_a.max().rename_axis(["tf", "set"]),
                      L.groupby(["b", "set"]).rank_b.max().rename_axis(["tf", "set"])]
                     ).groupby(level=["tf", "set"]).max().rename("n").reset_index()
    L = L.merge(size.rename(columns={"tf": "a", "n": "ls_a"}), on=["a", "set"], how="left")
    L = L.merge(size.rename(columns={"tf": "b", "n": "ls_b"}), on=["b", "set"], how="left")
    L["rank_pct_max"] = np.maximum(L.rank_a / L.ls_a, L.rank_b / L.ls_b)
    n_all = len(L)
    L = L[~L.set.str.contains("denovo")]
    n_known = len(L)
    L = L[(L.q_bh < 0.01) & (L.rank_pct_max <= 0.25)].copy()
    n_gate = len(L)

    db = sl.read_homer(a.homer)
    db.update({k: v for k, v in sl.read_meme(a.meme).items() if k not in db})
    L["has_matrix"] = L.motif.isin(db.keys())
    no_mat = L[~L.has_matrix].motif.value_counts()
    L = L[L.has_matrix].copy()
    L["family"] = L.motif.map(clean_name)

    reps = L.sort_values(["pair", "family", "p_both", "rank_pct_max"]).drop_duplicates(["pair", "family"])
    motifs = sorted(reps.motif.unique())
    cores = {m: sl.trim(db[m]) for m in motifs}
    art = list(sl.read_meme(a.artifacts).values())
    S_art = sl.sim_matrix([cores[m] for m in motifs], [sl.trim(x) for x in art]).max(axis=1)
    artefact = dict(zip(motifs, S_art >= SIM_DROP))
    S = pd.DataFrame(sl.sim_matrix([cores[m] for m in motifs], [cores[m] for m in motifs]), index=motifs, columns=motifs)

    rows, drop_art, drop_red, drop_cap = [], 0, 0, 0
    reps["own"] = reps.is_own_motif_a.astype(str).eq("True") | reps.is_own_motif_b.astype(str).eq("True")
    reps["not_own"] = ~reps.own
    for pair, g in reps.sort_values(["pair", "not_own", "p_both", "rank_pct_max"]).groupby("pair", sort=True):
        kept = []
        for r in g.itertuples():
            if artefact[r.motif] and not r.own:
                drop_art += 1
                continue
            if any(S.at[r.motif, k] >= SIM_DROP for k in kept):
                drop_red += 1
                continue
            if len(kept) >= MAX_FAMILIES:
                drop_cap += 1
                continue
            kept.append(r.motif)
            core = cores[r.motif]
            cons = sl.consensus(core)
            gc = (core[:, 1] + core[:, 2]).mean()
            rows.append(dict(pair=pair, a=r.a, b=r.b, family=r.family, motif=r.motif, set=r.set,
                             p_both=r.p_both, q_bh=r.q_bh, rank_pct_max=round(r.rank_pct_max, 4),
                             n_panel_tfs_passing=r.n_panel_tfs_passing, own_motif=bool(r.own),
                             core=cons, core_len=len(core), core_gc=round(gc, 3), gc_family=bool(gc >= GC_FAMILY)))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    per = out.groupby("pair").size()
    print(f"lookup rows {n_all:,}; known {n_known:,}; pass gates 1-2 {n_gate:,}; motifs without a matrix "
          f"{int(no_mat.sum()):,} rows ({len(no_mat)} names)")
    print(f"families dropped: artefact {drop_art}, redundant {drop_red}, over cap {drop_cap}")
    print(f"pairs with >= 1 family {len(per)}, >= 2 {int((per >= 2).sum())}; families per pair median "
          f"{per.median():.0f}; combinations {int((per * (per + 1) // 2).sum()):,}; gc families {out.gc_family.mean():.0%}")
    if len(no_mat):
        print("top names without a matrix:", ", ".join(no_mat.index[:10]))


if __name__ == "__main__":
    main()
