#!/usr/bin/env python3
"""Anchor-centred hubs: one core region in the cliques of >= --min-tfs TFs, plus the partner
regions those TFs' cliques connect it to (no chaining of cliques across the chromosome).

Annotates every merged clique region (and one accessibility-matched null draw) with the
nearest gene TSS, distance, HEK293 ENCODE cCRE class, and loop-anchor flag, so cores can be
compared with lower-occupancy regions and the null.
"""
from __future__ import annotations

import argparse
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clique_hub_overlap as H  # noqa: E402


def load_tss(path):
    t = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            f = ln.split()
            t[f[0]].append((int(f[1]), f[3].split(".")[0]))
    out = {}
    for c, v in t.items():
        v.sort()
        out[c] = (np.array([x for x, _ in v]), [g for _, g in v])
    return out


def nearest(tss, c, s, e):
    if c not in tss:
        return "", np.nan
    pos, genes = tss[c]
    m = (s + e) // 2
    i = np.searchsorted(pos, m)
    best = min([j for j in (i - 1, i) if 0 <= j < len(pos)], key=lambda j: abs(pos[j] - m))
    d = 0 if s <= pos[best] <= e else min(abs(pos[best] - s), abs(pos[best] - e))
    return genes[best], d


def load_ccre(path):
    iv = defaultdict(list)
    for ln in open(path):
        f = ln.rstrip("\n").split("\t")
        if f[9] != "Unclassified":
            iv[f[0]].append((int(f[1]), int(f[2]), f[9]))
    out = {}
    for c, v in iv.items():
        v.sort()
        out[c] = (np.array([x[0] for x in v]), np.array([x[1] for x in v]), [x[2] for x in v])
    return out


def ccre_class(cc, c, s, e):
    if c not in cc:
        return "none"
    st, en, lab = cc[c]
    i = np.searchsorted(st, e)
    labs = set()
    j = i - 1
    while j >= 0 and j > i - 50:
        if en[j] > s:
            labs.update(lab[j].split(","))
        j -= 1
    if not labs:
        return "none"
    if "High-H3K4me3" in labs:
        return "promoter-like (H3K4me3)"
    if "High-H3K27ac" in labs:
        return "enhancer-like (H3K27ac)"
    return "CTCF-only"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hub-dir", type=Path, required=True, help="clique_hub_overlap output (blacklist removed)")
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--tss", type=Path, required=True)
    ap.add_argument("--ccre", type=Path, required=True)
    ap.add_argument("--min-tfs", type=int, default=5)
    ap.add_argument("--merge-gap", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--edge-loops", type=Path, nargs="*", default=[],
                    help="keep only clique edges on a loop (same rule as clique_hub_overlap.py --edge-loops)")
    ap.add_argument("--edge-slop", type=int, default=30_000)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    bl = H.load_bed_index(a.exclude)
    cliques, creg = {}, {}
    for ln in (a.hub_dir / "inputs.tsv").read_text().splitlines():
        tf, cpath, _ = ln.split("\t")
        cl = [(cid, regs) for cid, regs in H.load_cliques(Path(cpath))
              if regs[0][0] in H.KEEP and not any(H.hits(bl, *r) for r in regs)]
        if cl and a.edge_loops:
            lp = getattr(main, "_lp", None) or H.load_loop_pairs(a.edge_loops)
            main._lp = lp
            cl = [(f"{cid}:{i}-{j}", [regs[i], regs[j]]) for cid, regs in cl
                  for i in range(len(regs)) for j in range(i + 1, len(regs))
                  if H.edge_on_loop(lp, regs[i], regs[j], a.edge_slop)]
        if cl:
            cliques[tf] = cl
            creg[tf] = sorted({r for _, regs in cl for r in regs})
    hubs = H.merge_tfs(creg, a.merge_gap)
    hub_of = {}
    for i, h in enumerate(hubs):
        for tf, reg in h[4]:
            hub_of[(tf, reg)] = i
    name = [f"{h[0]}:{h[1]}-{h[2]}" for h in hubs]
    hr = pd.read_csv(a.hub_dir / "hub_regions.tsv", sep="\t").set_index("hub_region")

    tss = load_tss(a.tss)
    cc = load_ccre(a.ccre)

    def annot(c, s, e):
        g, d = nearest(tss, c, s, e)
        return g, d, ccre_class(cc, c, s, e)

    # all merged regions, with n_tfs
    rows = []
    for i, h in enumerate(hubs):
        g, d, k = annot(h[0], h[1], h[2])
        rows.append({"region": name[i], "n_tfs": len(h[3]), "nearest_gene": g, "dist_tss": d, "ccre": k,
                     "on_loop_anchor": int(hr.loc[name[i], "on_loop_anchor"]) if name[i] in hr.index else -1})
    allr = pd.DataFrame(rows)
    allr.to_csv(a.out_dir / "all_regions_annotated.tsv.gz", sep="\t", index=False)
    nd = pd.read_csv(a.hub_dir / "null_draw0_regions.tsv", sep="\t")
    nrows = []
    for r in nd.itertuples():
        c, se = r.region.split(":")
        s, e = map(int, se.split("-"))
        g, d, k = annot(c, s, e)
        nrows.append({"region": r.region, "n_tfs": r.n_tfs, "nearest_gene": g, "dist_tss": d, "ccre": k})
    pd.DataFrame(nrows).to_csv(a.out_dir / "null_regions_annotated.tsv.gz", sep="\t", index=False)

    # anchor-centred hubs
    by_hub_cliques = defaultdict(list)
    for tf, cl in cliques.items():
        for cid, regs in cl:
            hs = {hub_of[(tf, r)] for r in regs}
            for h in hs:
                by_hub_cliques[h].append((tf, cid, hs))
    cores, parts, compat = [], [], []
    for i, h in enumerate(hubs):
        if len(h[3]) < a.min_tfs:
            continue
        partner_tfs = defaultdict(set)
        ncl = 0
        tfc = Counter()
        nodes = []
        for tf, cid, hs in by_hub_cliques[i]:
            ncl += 1
            tfc[tf] += 1
            nodes.append(f"{tf}|{cid}")
            for p in hs - {i}:
                partner_tfs[p].add(tf)
        ps = sorted(partner_tfs, key=lambda p: -len(partner_tfs[p]))
        span_lo = min([hubs[p][1] for p in ps] + [h[1]])
        span_hi = max([hubs[p][2] for p in ps] + [h[2]])
        g, d, k = annot(h[0], h[1], h[2])
        cores.append({"core": name[i], "n_tfs": len(h[3]), "tfs": ",".join(sorted(h[3])), "n_cliques": ncl,
                      "n_partners": len(ps), "n_partners_shared_by_2plus_tfs": sum(len(partner_tfs[p]) >= 2 for p in ps),
                      "span_bp": span_hi - span_lo, "nearest_gene": g, "dist_tss": d, "ccre": k,
                      "on_loop_anchor": int(hr.loc[name[i], "on_loop_anchor"]) if name[i] in hr.index else -1})
        keep = [i] + [p for p in ps if len(partner_tfs[p]) >= 2]
        compat.append({"n_tfs": len(h[3]), "n_cliques": ncl, "n_regions": len(keep),
                       "locus": name[i], "frac_regions_on_loop_anchor": np.nan,
                       "hub_regions": ";".join(name[q] for q in sorted(keep, key=lambda q: (hubs[q][1]))),
                       "cliques": ";".join(nodes),
                       "tfs": ",".join(f"{t}({n})" for t, n in tfc.most_common())})
        for p in ps:
            pg, pd_, pk = annot(*hubs[p][:3])
            parts.append({"core": name[i], "partner": name[p], "partner_n_tfs_total": len(hubs[p][3]),
                          "n_tfs_linking": len(partner_tfs[p]), "tfs_linking": ",".join(sorted(partner_tfs[p])),
                          "distance_bp": abs((hubs[p][1] + hubs[p][2]) // 2 - (h[1] + h[2]) // 2),
                          "partner_gene": pg, "partner_dist_tss": pd_, "partner_ccre": pk})
    C = pd.DataFrame(cores).sort_values(["n_tfs", "n_cliques"], ascending=False)
    C.to_csv(a.out_dir / "anchor_hubs.tsv", sep="\t", index=False)
    pd.DataFrame(parts).to_csv(a.out_dir / "anchor_hub_partners.tsv", sep="\t", index=False)
    pd.DataFrame(compat).sort_values(["n_tfs", "n_cliques"], ascending=False).to_csv(
        a.out_dir / "multi_tf_clique_hubs.tsv", sep="\t", index=False)  # same columns as clique_hub_overlap.py, for plotting
    print(f"anchor hubs (core in >= {a.min_tfs} TFs' cliques): {len(C)}; >=10 TFs: {(C.n_tfs >= 10).sum()}")
    print(f"partners per hub median {C.n_partners.median():.0f}; span median {C.span_bp.median() / 1e3:.0f} kb; "
          f"core within 1 kb of a TSS: {(C.dist_tss <= 1000).mean():.0%}")
    print("cCRE class, cores vs all regions vs null:")
    nr = pd.DataFrame(nrows)
    tab = pd.DataFrame({"cores": C.ccre.value_counts(normalize=True),
                        "regions in 1 TF's cliques": allr[allr.n_tfs == 1].ccre.value_counts(normalize=True),
                        "null draw": nr.ccre.value_counts(normalize=True)}).fillna(0).round(3)
    print(tab.to_string())
    tab.to_csv(a.out_dir / "ccre_class_fractions.tsv", sep="\t")
    print(C.head(20).drop(columns=["tfs"]).to_string(index=False))


if __name__ == "__main__":
    main()
