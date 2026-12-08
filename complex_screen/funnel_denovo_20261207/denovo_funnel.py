"""De novo motif layer for the TF-pair funnel (2026-12-07; replaces the known-database shared-motif layer of funnel_v2_20261120, which is kept).

A pair passes when the two TFs' OWN HOMER de novo words are similar: Tomtom q <= 0.05 between a word from TF A's run and a word from TF B's run
(all A words x all B words, Pearson, min overlap 5, as pair_sheet/build_pair_sheet.py), where BOTH words
  - come from the per-TF raw runs (pair_motif_composite/per_tf_raw: HOMER 5.1 de novo, len 8/10/12, top 5,000 lab MACS2 summits +/- 100 bp in
    union ATAC, discovery = odd autosomes, matched open-chromatin background) with fold >= 1.5 and HOMER p <= 1e-10;
  - belong to a de novo family (per_tf_raw/denovo_families.tsv; membership = first family representative in index order with HOMER-style
    column-Pearson similarity >= 0.6, the denovo_share.py clustering rule) found in <= 10 of the 79 TFs (drops GC / promoter-grammar words);
  - whose family has no Codebook artifact match (per_tf_raw/denovo_families_codebook_full.tsv, 37 artifact PWMs);
  - main rule only: whose family is enriched in that TF's HELD-OUT sites (per_tf_raw/family_val.tsv: FIMO p <= 1e-4 presence of the family
    representative, even autosomes + chrX foreground vs matched background, fold > 1 and one-sided Fisher p < 0.05).
The discovery-only variant (no held-out requirement) is reported alongside. Pairs with a TF that has no de novo run are UNTESTABLE, not failed.
Funnel: candidates_frozen_v2 (1,198) -> motif -> Boltz (annotation) -> AF3 5-seed -> triple; side by side with the database-motif funnel.

Run on a Longleaf node (MEME 5.5.7):  python denovo_funnel.py [n_proc]
Writes (this folder): word_families.tsv, pair_denovo_motif_1198.tsv, funnel_denovo_vs_db.tsv, triple_strong_denovo.txt, triple_any_denovo.txt,
compare_triple.tsv, motif_matrices_denovo.tsv
"""
import io
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

X = Path("/work/users/d/y/dyy12/XuLab")
CS = X / "complex_screen"
PM = CS / "pair_motif_composite"
G = PM / "per_tf_raw"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(X / "paper_figures/figure4"))
from prepare_denovo_words import denovo, meme, sh  # noqa: E402

MAXTF = 10


def simf(a, b):
    """HOMER-style column Pearson over the best offset / strand (denovo_share.py)."""
    best = -1.0
    for bb in (b, b[::-1, ::-1]):
        La, Lb = len(a), len(bb)
        mn = min(La, Lb) // 2 + 1
        for off in range(-(Lb - 1), La):
            lo, hi = min(0, off), max(La, off + Lb)
            if min(La, off + Lb) - max(0, off) < mn:
                continue
            A = np.full((hi - lo, 4), .25)
            B = A.copy()
            A[-lo:-lo + La] = a
            B[off - lo:off - lo + Lb] = bb
            x = A.ravel() - A.mean()
            y = B.ravel() - B.mean()
            d = np.sqrt((x * x).sum() * (y * y).sum())
            if d > 0:
                best = max(best, float((x * y).sum() / d))
    return best


def read_reps():
    reps, cur = [], None
    for l in open(G / "denovo_cmp/reps.meme"):
        if l.startswith("MOTIF"):
            cur = []
            reps.append(cur)
        elif cur is not None and l.strip() and l[0] in "0123456789. " and "letter" not in l:
            v = l.split()
            if len(v) == 4:
                cur.append([float(z) for z in v])
    return [np.array(r) for r in reps]


REPS = None


def fam_of(M):
    M = M / M.sum(1, keepdims=True)
    for k, r in enumerate(REPS):
        if simf(M, r) >= 0.6:
            return k
    return -1


def tomtom_pair(args):
    a, b, tmp = args
    d = Path(tmp) / f"{a}__{b}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.meme").write_text(meme([(m["id"], m["M"]) for m in W[a]]))
    (d / "b.meme").write_text(meme([(m["id"], m["M"]) for m in W[b]]))
    txt = sh(f"module load meme/5.5.7 >/dev/null 2>&1; tomtom -no-ssc -verbosity 1 -text -min-overlap 5 -dist pearson -thresh 1 -evalue {d}/a.meme {d}/b.meme")
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    t = pd.read_csv(io.StringIO(txt), sep="\t", comment="#")
    t["pair_a"], t["pair_b"] = a, b
    return t


W = {}


def main():
    global REPS, W
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    C = pd.read_csv(CS / "candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t")
    C = C[C.candidate].copy()
    tfs = sorted(set(C.tf_a) | set(C.tf_b))
    W = {t: denovo(t) for t in tfs}
    W = {t: w for t, w in W.items() if w}
    untest_tf = sorted(set(tfs) - set(W))
    print("TFs with de novo words:", len(W), "| no de novo run:", untest_tf, flush=True)

    # word -> family (exact clustering rule), generic / artifact / held-out flags
    REPS = read_reps()
    F = pd.read_csv(G / "denovo_families_codebook_full.tsv", sep="\t").set_index("family")
    V = pd.read_csv(G / "family_val.tsv", sep="\t").set_index(["tf", "family"])
    allw = [(t, m) for t in W for m in W[t]]
    with Pool(nproc) as p:
        fams = p.map(fam_of, [m["M"] for _, m in allw], chunksize=20)
    rows = []
    for (t, m), k in zip(allw, fams):
        ntf = int(F.n_tf.get(k, 0)) if k >= 0 else 0
        art = F.art.get(k, np.nan) if k >= 0 else np.nan
        fo, pv = (V.loc[(t, k), "fold"], V.loc[(t, k), "p"]) if (t, k) in V.index else (np.nan, np.nan)
        m.update(family=k, n_tf=ntf, art=art if isinstance(art, str) else "", ho_fold=fo, ho_p=pv)
        m["spec"] = (k >= 0) and ntf <= MAXTF and not m["art"]
        m["heldout"] = bool(fo > 1 and pv < 0.05)
        rows.append(dict(tf=t, word_id=m["id"], word=m["cons"], log10p=round(m["log10p"], 1), fold=round(m["fold"], 2), family=k, family_n_tf=ntf,
                         codebook_artifact=m["art"], specific=m["spec"], heldout_fold=fo, heldout_p=pv, heldout_ok=m["heldout"]))
    WF = pd.DataFrame(rows)
    WF.to_csv(HERE / "word_families.tsv", sep="\t", index=False)
    print("words:", len(WF), "| specific:", int(WF.specific.sum()), "| specific + held-out:", int((WF.specific & WF.heldout_ok).sum()),
          "| unassigned to a family:", int((WF.family < 0).sum()), flush=True)

    testable = C[C.tf_a.isin(W) & C.tf_b.isin(W)]
    tmp = HERE / "_tmp"
    tmp.mkdir(exist_ok=True)
    with Pool(nproc) as p:
        TT = p.map(tomtom_pair, [(a, b, str(tmp)) for a, b in zip(testable.tf_a, testable.tf_b)], chunksize=4)
    tmp.rmdir()
    TTd = dict(zip(zip(testable.tf_a, testable.tf_b), TT))
    info = {m["id"]: m for t in W for m in W[t]}
    out = []
    for r in C.itertuples():
        base = dict(pair=r.pair, tf_a=r.tf_a, tf_b=r.tf_b, best_pct=r.best_pct, best_matrix=r.best_matrix, boltz_tier=r.boltz_tier, af3_5seed=r.af3_5seed_final)
        if r.tf_a not in W or r.tf_b not in W:
            miss = ",".join(t for t in (r.tf_a, r.tf_b) if t not in W)
            out.append({**base, "motif_heldout": "untestable", "motif_discovery": "untestable", "note": f"no de novo run for {miss}"})
            continue
        t = TTd[(r.tf_a, r.tf_b)].sort_values(["q-value", "p-value"])
        ok = t["q-value"] <= 0.05
        sa = t.Query_ID.map(lambda i: info[i]["spec"])
        sb = t.Target_ID.map(lambda i: info[i]["spec"])
        ha = t.Query_ID.map(lambda i: info[i]["heldout"])
        hb = t.Target_ID.map(lambda i: info[i]["heldout"])
        disc = t[ok & sa & sb]
        hold = t[ok & sa & sb & ha & hb]
        row = {**base, "motif_heldout": "pass" if len(hold) else "fail", "motif_discovery": "pass" if len(disc) else "fail", "note": ""}
        for lab, s in (("heldout", hold), ("discovery", disc)):
            if len(s):
                b = s.iloc[0]
                A, B = info[b.Query_ID], info[b.Target_ID]
                row.update({f"{lab}_word_A": A["cons"], f"{lab}_word_B": B["cons"], f"{lab}_q": float(b["q-value"]), f"{lab}_orientation": b.Orientation,
                            f"{lab}_id_A": A["id"], f"{lab}_id_B": B["id"], f"{lab}_family_n_tf_A": A["n_tf"], f"{lab}_family_n_tf_B": B["n_tf"],
                            f"{lab}_n_word_pairs": len(s)})
        out.append(row)
    P = pd.DataFrame(out)
    D = pd.read_csv(PM / "motif_tables/pair_shared_motifs_v2_all3081.tsv", sep="\t").set_index("pair")
    P["motif_db_v2"] = P.pair.map(lambda p: "pass" if str(D.motif_specific_noCB.get(p)) == "True" else "fail")
    P.to_csv(HERE / "pair_denovo_motif_1198.tsv", sep="\t", index=False)

    def funnel(col):
        m = P[col] == "pass"
        s5, w5 = P.af3_5seed == "strong", P.af3_5seed == "weak"
        return [("candidates_frozen_v2", len(P)), ("untestable (a TF has no de novo run)", int((P[col] == "untestable").sum()) if col != "motif_db_v2" else 0),
                ("motif pass", int(m.sum())), ("motif & Boltz strong", int((m & (P.boltz_tier == "strong")).sum())),
                ("motif & Boltz weak", int((m & (P.boltz_tier == "weak")).sum())), ("motif & AF3 5-seed run", int((m & (P.af3_5seed != "not_run")).sum())),
                ("triple: motif & AF3 strong", int((m & s5).sum())), ("motif & AF3 weak", int((m & w5).sum())), ("triple: motif & AF3 strong or weak", int((m & (s5 | w5)).sum()))]
    FU = pd.DataFrame({"step": [s for s, _ in funnel("motif_db_v2")]})
    for col, lab in (("motif_db_v2", "database motif (v2, old)"), ("motif_heldout", "de novo words, held-out validated (new, main)"),
                     ("motif_discovery", "de novo words, discovery only")):
        FU[lab] = [n for _, n in funnel(col)]
    FU.to_csv(HERE / "funnel_denovo_vs_db.tsv", sep="\t", index=False)
    print(FU.to_string(index=False))

    S5 = P.af3_5seed == "strong"
    A5 = P.af3_5seed.isin(["strong", "weak"])
    cmp = []
    for lab, af in (("15 strong", S5), ("39 strong or weak", A5)):
        old = set(P[(P.motif_db_v2 == "pass") & af].pair)
        for col in ("motif_heldout", "motif_discovery"):
            new = set(P[(P[col] == "pass") & af].pair)
            unt = set(P[(P[col] == "untestable") & af].pair)
            for p in sorted(old | new | unt):
                st = "stays" if p in old and p in new else ("dropped" if p in old and p not in unt else ("untestable" if p in unt else "added"))
                if p in old and p in unt:
                    st = "untestable (was in old set)"
                cmp.append(dict(set=lab, rule=col, pair=p, status=st, af3_5seed=P.set_index("pair").af3_5seed[p]))
    CM = pd.DataFrame(cmp)
    CM.to_csv(HERE / "compare_triple.tsv", sep="\t", index=False)
    srt = lambda m: P[m].sort_values("best_pct", ascending=False).pair
    srt(S5 & (P.motif_heldout == "pass")).to_csv(HERE / "triple_strong_denovo.txt", index=False, header=False)
    srt(A5 & (P.motif_heldout == "pass")).to_csv(HERE / "triple_any_denovo.txt", index=False, header=False)

    mats = []
    for r in P[P.motif_heldout == "pass"].itertuples():
        for who, i in (("A", r.heldout_id_A), ("B", r.heldout_id_B)):
            for j, v in enumerate(info[i]["M"]):
                mats.append(dict(pair=r.pair, tf=who, word=info[i]["cons"], position=j + 1, A=v[0], C=v[1], G=v[2], T=v[3]))
    pd.DataFrame(mats).to_csv(HERE / "motif_matrices_denovo.tsv", sep="\t", index=False)
    print(CM.to_string(index=False))


if __name__ == "__main__":
    main()
