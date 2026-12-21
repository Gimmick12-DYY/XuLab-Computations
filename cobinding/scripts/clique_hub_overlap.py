#!/usr/bin/env python3
"""Overlap of co-binding cliques across TFs: do multi-TF hubs exist?

For every TF with Our Run (1st-step Cicero) cliques:
  * clique regions are pooled and merged across TFs (overlap or gap <= --merge-gap)
    into hub regions; each hub region records which TFs have it in a clique;
  * cliques from different TFs that share >= --min-shared hub regions are linked;
    connected groups of such cliques are multi-TF clique hubs;
  * a TF x TF table counts shared clique regions.
Control: for each TF, draw the same number of regions from its own Cicero peak set
(all peaks it was tested on), matched to the clique regions on accessibility (number of
cells with a fragment in the peak, in deciles of that TF's peaks), --n-null times, and
redo the region-level counts. Hubs that also appear in these draws are open-chromatin
hotspots, not clique co-binding. chrM, chrY and non-canonical contigs are dropped.
"""
from __future__ import annotations

import argparse
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import scipy.io as sio

KEEP = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
import numpy as np
import pandas as pd


def parse(r: str):
    r = r.strip()
    if ":" in r:
        c, se = r.split(":")
        s, e = se.split("-")
    else:
        c, s, e = r.split("_")
    return c, int(s), int(e)


def load_cliques(path: Path):
    d = pd.read_csv(path, sep="\t", usecols=["clique_id", "regions"])
    return [(str(r.clique_id), [parse(x) for x in str(r.regions).split(";")]) for r in d.itertuples()]


def load_pool(path: Path):
    """Peaks a TF was tested on, with the number of cells that have a fragment in each."""
    with gzip.open(path, "rt") as fh:
        regs = [parse(x) for x in fh if x.strip()]
    M = sio.mmread(gzip.open(path.parent / "matrix.mtx.gz")).tocsr()
    if M.shape[0] != len(regs):
        M = M.T.tocsr()
    acc = np.diff(M.indptr)
    return {r: int(a) for r, a in zip(regs, acc) if r[0] in KEEP}


def merge_tfs(sets: dict[str, list], gap: int):
    """sets: TF -> list of (chrom, s, e). Returns list of hubs (chrom, s, e, set(TFs), [(tf, region)])."""
    rows = [(c, s, e, tf) for tf, regs in sets.items() for c, s, e in regs]
    rows.sort()
    hubs = []
    cur = None
    for c, s, e, tf in rows:
        if cur and c == cur[0] and s <= cur[2] + gap:
            cur[2] = max(cur[2], e)
            cur[3].add(tf)
            cur[4].append((tf, (c, s, e)))
        else:
            if cur:
                hubs.append(cur)
            cur = [c, s, e, {tf}, [(tf, (c, s, e))]]
    if cur:
        hubs.append(cur)
    return hubs


def load_bed_index(path: Path):
    op = gzip.open if str(path).endswith(".gz") else open
    iv = defaultdict(list)
    with op(path, "rt") as fh:
        for ln in fh:
            f = ln.split()
            if len(f) >= 3 and not ln.startswith(("#", "track")):
                iv[f[0]].append((int(f[1]), int(f[2])))
    return {c: (np.array(sorted(v))[:, 0], np.array(sorted(v))[:, 1]) for c, v in iv.items()}


def load_anchor_index(paths):
    iv = defaultdict(list)
    for p in paths:
        with open(p) as fh:
            for ln in fh:
                f = ln.split()
                if len(f) < 6 or ln.startswith("#"):
                    continue
                iv[f[0]].append((int(f[1]), int(f[2])))
                iv[f[3]].append((int(f[4]), int(f[5])))
    out = {}
    for c, v in iv.items():
        v = np.array(sorted(v))
        # merge so the end coordinates stay sorted
        ms, me = [v[0, 0]], [v[0, 1]]
        for s_, e_ in v[1:]:
            if s_ <= me[-1]:
                me[-1] = max(me[-1], e_)
            else:
                ms.append(s_); me.append(e_)
        out[c] = (np.array(ms), np.array(me))
    return out


def hits(idx, c, s, e):
    if c not in idx:
        return False
    st, en = idx[c]
    i = np.searchsorted(st, e, side="left")
    return i > 0 and en[i - 1] > s if i else False


def load_loop_pairs(paths):
    """chrom -> (sorted anchor-A starts, array of [as, ae, bs, be]) with A upstream of B."""
    lp = defaultdict(list)
    for p in paths:
        with open(p) as fh:
            for ln in fh:
                f = ln.split()
                if len(f) < 6 or ln.startswith("#") or f[0] != f[3]:
                    continue
                x = (int(f[1]), int(f[2]), int(f[4]), int(f[5]))
                if x[0] > x[2]:
                    x = (x[2], x[3], x[0], x[1])
                lp[f[0]].append(x)
    out = {}
    for c, v in lp.items():
        v = np.array(sorted(v))
        out[c] = (v[:, 0], v)
    return out


def edge_on_loop(lp, r1, r2, slop, maxw=10_000):
    if r1[0] != r2[0] or r1[0] not in lp:
        return False
    if r1[1] > r2[1]:
        r1, r2 = r2, r1
    st, v = lp[r1[0]]
    i0 = np.searchsorted(st, r1[1] - slop - maxw, side="left")
    i1 = np.searchsorted(st, r1[2] + slop, side="right")
    for k in range(i0, i1):
        a_s, a_e, b_s, b_e = v[k]
        if a_s <= r1[2] + slop and a_e >= r1[1] - slop and b_s <= r2[2] + slop and b_e >= r2[1] - slop:
            return True
    return False


BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10 ** 6, ">=10")]


def bin_of(n):
    for lo, hi, lab in BINS:
        if lo <= n <= hi:
            return lab


def ntf_counts(hubs):
    return Counter(len(h[3]) for h in hubs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", type=Path, required=True, help="TSV: tf, cliques.tsv, regions.tsv.gz")
    ap.add_argument("--merge-gap", type=int, default=500)
    ap.add_argument("--min-shared", type=int, default=2)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, default=None,
                    help="BED(.gz) of regions to drop (e.g. ENCODE blacklist); cliques touching them are dropped")
    ap.add_argument("--loops", type=Path, nargs="*", default=[],
                    help="Peakachu bedpe files; hub regions overlapping a loop anchor are flagged")
    ap.add_argument("--edge-loops", type=Path, nargs="*", default=[],
                    help="Peakachu bedpe files; keep only clique edges whose two ends sit on the two anchors "
                         "of one loop (within --edge-slop), and draw the control only from peaks near an anchor")
    ap.add_argument("--edge-slop", type=int, default=30_000)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    cliques, pools, creg = {}, {}, {}
    for ln in a.table.read_text().splitlines():
        tf, cpath, ppath = ln.split("\t")
        cl = load_cliques(Path(cpath))
        if not cl:
            continue
        cl = [(cid, regs) for cid, regs in cl if regs[0][0] in KEEP]
        if not cl:
            continue
        cliques[tf] = cl
        creg[tf] = sorted({r for _, regs in cl for r in regs})
        pools[tf] = load_pool(Path(ppath))
        miss = sum(1 for r in creg[tf] if r not in pools[tf])
        if miss:
            print(f"  {tf}: {miss} clique regions not found in its peak matrix")
    if a.exclude:
        bl = load_bed_index(a.exclude)
        nb = 0
        for tf in list(cliques):
            keep = [(cid, regs) for cid, regs in cliques[tf] if not any(hits(bl, *r) for r in regs)]
            nb += len(cliques[tf]) - len(keep)
            if not keep:
                del cliques[tf], creg[tf], pools[tf]
                continue
            cliques[tf] = keep
            creg[tf] = sorted({r for _, regs in keep for r in regs})
            pools[tf] = {r: v for r, v in pools[tf].items() if not hits(bl, *r)}
        print(f"exclude {a.exclude.name}: dropped {nb:,} cliques that touch it")
    if a.edge_loops:
        lp = load_loop_pairs(a.edge_loops)
        near = load_anchor_index(a.edge_loops)
        n_in = n_out = 0
        for tf in list(cliques):
            edges = []
            for cid, regs in cliques[tf]:
                for i in range(len(regs)):
                    for j in range(i + 1, len(regs)):
                        n_in += 1
                        if edge_on_loop(lp, regs[i], regs[j], a.edge_slop):
                            edges.append((f"{cid}:{i}-{j}", [regs[i], regs[j]]))
            n_out += len(edges)
            if not edges:
                del cliques[tf], creg[tf], pools[tf]
                continue
            cliques[tf] = edges
            creg[tf] = sorted({r for _, regs in edges for r in regs})
            pools[tf] = {r: v for r, v in pools[tf].items()
                         if hits(near, r[0], r[1] - a.edge_slop, r[2] + a.edge_slop)}
        print(f"loop-supported clique edges kept: {n_out:,} of {n_in:,}; control drawn from peaks within "
              f"{a.edge_slop:,} bp of a loop anchor")
    anchors = load_anchor_index(a.loops) if a.loops else None
    tfs = sorted(cliques)
    print(f"{len(tfs)} TFs with cliques; clique regions per TF median "
          f"{int(np.median([len(creg[t]) for t in tfs]))}, total {sum(len(creg[t]) for t in tfs):,}")

    # ---- region-level hubs --------------------------------------------------
    hubs = merge_tfs(creg, a.merge_gap)
    obs = ntf_counts(hubs)
    hub_of = {}
    for i, h in enumerate(hubs):
        for tf, reg in h[4]:
            hub_of[(tf, reg)] = i
    rows = []
    for i, h in enumerate(hubs):
        rows.append({"hub_region": f"{h[0]}:{h[1]}-{h[2]}", "n_tfs": len(h[3]),
                     "on_loop_anchor": int(hits(anchors, h[0], h[1], h[2])) if anchors else -1,
                     "tfs": ",".join(sorted(h[3]))})
    hr = pd.DataFrame(rows).sort_values("n_tfs", ascending=False)
    hr.to_csv(a.out_dir / "hub_regions.tsv", sep="\t", index=False)

    # ---- null: same number of regions from each TF's own peak set ----------
    rng = np.random.default_rng(a.seed)
    strata = {}
    for tf in tfs:
        regs = list(pools[tf])
        acc = np.array([pools[tf][r] for r in regs])
        edges = np.unique(np.quantile(acc, np.linspace(0, 1, 11)))
        b = np.clip(np.searchsorted(edges, acc, side="right") - 1, 0, len(edges) - 2)
        bins = defaultdict(list)
        for r, k in zip(regs, b):
            bins[k].append(r)
        want = Counter()
        for r in creg[tf]:
            if r in pools[tf]:
                k = int(np.clip(np.searchsorted(edges, pools[tf][r], side="right") - 1, 0, len(edges) - 2))
                want[k] += 1
        strata[tf] = (bins, want)
    ks = [2, 3, 5, 10, 20]
    null = {k: [] for k in ks}
    null_pair = defaultdict(list)
    null_hist, null_loop = [], []
    for it in range(a.n_null):
        draw = {}
        for tf in tfs:
            bins, want = strata[tf]
            out = []
            for k, n in want.items():
                pool = bins[k]
                idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
                out.extend(pool[j] for j in idx)
            draw[tf] = out
        nh = merge_tfs(draw, a.merge_gap)
        cnt = ntf_counts(nh)
        null_hist.append(dict(cnt))
        if anchors:
            tot, on = Counter(), Counter()
            for h in nh:
                b = bin_of(len(h[3])); tot[b] += 1
                on[b] += hits(anchors, h[0], h[1], h[2])
            null_loop.append({b: on[b] / tot[b] if tot[b] else np.nan for _, _, b in BINS})
        if it == 0:
            pd.DataFrame([{"region": f"{h[0]}:{h[1]}-{h[2]}", "n_tfs": len(h[3])} for h in nh]).to_csv(
                a.out_dir / "null_draw0_regions.tsv", sep="\t", index=False)
        for k in ks:
            null[k].append(sum(v for n_, v in cnt.items() if n_ >= k))
        pc = Counter()
        for h in nh:
            ts = sorted(h[3])
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    pc[(ts[i], ts[j])] += 1
        for key, v in pc.items():
            null_pair[key].append(v)
        if (it + 1) % 25 == 0:
            print(f"  null {it + 1}/{a.n_null}", flush=True)

    summ = []
    for k in ks:
        o = sum(v for n_, v in obs.items() if n_ >= k)
        arr = np.array(null[k])
        p = (1 + np.sum(arr >= o)) / (1 + len(arr))
        summ.append({"hub regions bound in cliques of >=k TFs": k, "observed": o,
                     "null median": float(np.median(arr)), "null 95th pct": float(np.percentile(arr, 95)),
                     "obs / null median": o / np.median(arr) if np.median(arr) else np.nan, "p": p})
    kmax = max(max(obs), max(max(d) for d in null_hist if d))
    nh_df = pd.DataFrame([[d.get(k, 0) for k in range(1, kmax + 1)] for d in null_hist],
                         columns=[str(k) for k in range(1, kmax + 1)])
    nh_df.to_csv(a.out_dir / "null_ntf_hist.tsv", sep="\t", index=False)
    pd.DataFrame([{"n_tfs": k, "observed": obs.get(k, 0)} for k in range(1, kmax + 1)]).to_csv(
        a.out_dir / "obs_ntf_hist.tsv", sep="\t", index=False)
    if anchors:
        pd.DataFrame(null_loop).to_csv(a.out_dir / "null_loop_by_bin.tsv", sep="\t", index=False)
        tot, on = Counter(), Counter()
        for h in hubs:
            b = bin_of(len(h[3])); tot[b] += 1
            on[b] += hits(anchors, h[0], h[1], h[2])
        pd.DataFrame([{"bin": b, "n_regions": tot[b], "on_anchor": on[b],
                       "frac": on[b] / tot[b] if tot[b] else np.nan} for _, _, b in BINS]).to_csv(
            a.out_dir / "obs_loop_by_bin.tsv", sep="\t", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(a.out_dir / "hub_region_summary.tsv", sep="\t", index=False)
    print(sm.to_string(index=False))

    # ---- TF x TF shared clique regions --------------------------------------
    pc = Counter()
    for h in hubs:
        ts = sorted(h[3])
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                pc[(ts[i], ts[j])] += 1
    prow = []
    for i, x in enumerate(tfs):
        for y in tfs[i + 1:]:
            o = pc.get((x, y), 0)
            arr = np.array(null_pair.get((x, y), []) + [0] * (a.n_null - len(null_pair.get((x, y), []))))
            exp = float(arr.mean())
            prow.append({"tf1": x, "tf2": y, "shared_clique_regions": o,
                         "jaccard": o / (len(creg[x]) + len(creg[y]) - o) if o else 0.0,
                         "expected_from_peaks": exp, "obs_over_expected": (o + 1) / (exp + 1),
                         "p": (1 + np.sum(arr >= o)) / (1 + a.n_null)})
    pt = pd.DataFrame(prow).sort_values(["obs_over_expected", "shared_clique_regions"], ascending=False)
    pt.to_csv(a.out_dir / "tf_pair_shared_regions.tsv", sep="\t", index=False)

    # ---- clique-level hubs ---------------------------------------------------
    G = nx.Graph()
    by_hub = defaultdict(list)
    chubs = {}
    for tf in tfs:
        for cid, regs in cliques[tf]:
            node = f"{tf}|{cid}"
            hs = {hub_of[(tf, r)] for r in regs}
            chubs[node] = hs
            G.add_node(node, tf=tf)
            for h in hs:
                by_hub[h].append(node)
    pair_shared = Counter()
    for h, nodes in by_hub.items():
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if u.split("|")[0] != v.split("|")[0]:
                    pair_shared[tuple(sorted((u, v)))] += 1
    for (u, v), n in pair_shared.items():
        if n >= a.min_shared:
            G.add_edge(u, v, shared=n)
    comps = [c for c in nx.connected_components(G) if len({G.nodes[n]["tf"] for n in c}) >= 2]
    crow = []
    for c in comps:
        tfset = Counter(G.nodes[n]["tf"] for n in c)
        hs = set().union(*(chubs[n] for n in c))
        locs = sorted({(hubs[h][0], hubs[h][1], hubs[h][2]) for h in hs})
        lf = (np.mean([hits(anchors, *l) for l in locs]) if anchors else np.nan)
        crow.append({"n_tfs": len(tfset), "n_cliques": len(c), "n_regions": len(hs),
                     "locus": f"{locs[0][0]}:{locs[0][1]}-{max(l[2] for l in locs)}",
                     "frac_regions_on_loop_anchor": lf,
                     "hub_regions": ";".join(f"{l[0]}:{l[1]}-{l[2]}" for l in locs),
                     "cliques": ";".join(sorted(c)),
                     "tfs": ",".join(f"{t}({n})" for t, n in tfset.most_common())})
    ch = pd.DataFrame(crow).sort_values(["n_tfs", "n_cliques"], ascending=False) if crow else pd.DataFrame()
    ch.to_csv(a.out_dir / "multi_tf_clique_hubs.tsv", sep="\t", index=False)
    n_any = sum(1 for n in G if G.degree(n) > 0)
    print(f"cliques {G.number_of_nodes():,}; sharing >= {a.min_shared} regions with another TF's clique: {n_any:,}")
    print(f"multi-TF clique hubs: {len(comps)}; with >=3 TFs: {sum(1 for r in crow if r['n_tfs'] >= 3)}; "
          f">=5 TFs: {sum(1 for r in crow if r['n_tfs'] >= 5)}")
    if len(ch):
        print(ch.head(15).to_string(index=False))
    print("top TF pairs (obs/expected, >= 5 shared):")
    print(pt[pt.shared_clique_regions >= 5].head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
