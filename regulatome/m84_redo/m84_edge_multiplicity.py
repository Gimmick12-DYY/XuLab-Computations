# m84: coordinated-binding edges and ABC links counted once across TFs (SPEC.md, "Edges shared by several TFs"). m81 code for regions, loops and link sets.
import sys, os; sys.argv = ["x"]; _f = "/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_hub_edges_hic.py"; _s = open(_f).read(); exec(_s[:_s.index('\nif __name__ == "__main__":')])
import shutil
KO, KC = [np.load(f"{R}/m84_redo/out/{k}_top1000/keep.npz", allow_pickle=True)["keep"] for k in ("own", "current")]; OUTD = f"{R}/m84_redo/out/edge_multiplicity"; os.makedirs(OUTD, exist_ok=True); XLO = f"{O}/tf_abc_hub_overlap.xlsx"
LS = ["own, all links", "own, top 1,000", "old ABC, all links", "old ABC, top 1,000"]; W5 = 5000
def links(t):
    a = P79.index(t); z = np.load(f"{O}/links/{t}.E-peak.A-own.npz"); k = z["reads"] >= 5; o = [z[x][k].astype(np.int64) for x in ("gene", "start", "end")]; f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c = [np.zeros(0, np.int64)] * 3
    if os.path.exists(f) and os.path.getsize(f):
        y = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); y = y[y.q >= -np.log10(.05)]
        if len(y): g, s, e, _ = cur(t, a, y.c.values.astype(str), (y.s + y.off).values.astype(np.int64)); c = [g.astype(np.int64), s.astype(np.int64), e.astype(np.int64)]
    return t, {LS[0]: o, LS[1]: [v[KO[a][o[0]] > 0] for v in o], LS[2]: c, LS[3]: [v[KC[a][c[0]] > 0] for v in c]}
def edges(t):  # Hi-C supported edges of one TF, as m81 one()
    cl = [str(x).split(";") for x in pd.read_csv(inp[t], sep="\t", usecols=["regions"]).regions]; X = np.array(sorted({x for c in cl for x in c})); rc, rs, re_ = reg(X); k = np.isin(rc, CHS); X, rc, rs, re_ = X[k], rc[k], rs[k], re_[k]; ix = {x: i for i, x in enumerate(X)}; mid = (rs + re_) // 2; P = set()
    for c in cl: v = sorted(ix[x] for x in c if x in ix); P.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)) if rc[v[x]] == rc[v[y]])
    P = np.array(sorted(P), np.int64).reshape(-1, 2)
    if not len(P): return None
    d = np.abs(mid[P[:, 0]] - mid[P[:, 1]]); own = np.array([t in x for x in HTF]) & (H.n_tfs.values >= 2); hub = ov((rc, rs, re_), tuple(x[own] for x in HR)); se_ = (rc == "chr19") & (rs < SE[1]) & (re_ > SE[0]); node = np.where(se_, "SE", np.where((rc == "chr19") & (mid > W0) & (mid <= W1), (mid // 10000).astype(str), ""))
    se = np.array([SEK.get((t,) + tuple(sorted((node[i], node[j]))), -1) if node[i] and node[j] else -1 for i, j in P]); A = anchors(rc, rs, re_); lo = onloop(A, P[:, 0], P[:, 1]); lo = np.where(se >= 0, SEE.on_loop.values[np.maximum(se, 0)] == 1, lo); k = ((d > 25000) | (se >= 0)) & lo; P, d, se = P[k], d[k], se[k]
    if not len(P): return None
    nd = np.where(se_, "SE", (mid // 10000).astype(str)); b = np.array([rc[i] + ":" + "-".join(sorted((nd[i], nd[j]), key=lambda v: (v == "SE", int(v) if v != "SE" else 0))) for i, j in P]); i, j = P.T
    return pd.DataFrame(dict(TF=t, c=rc[i], s1=rs[i], e1=re_[i], s2=rs[j], e2=re_[j], far=d > 25000, hub=hub[i] | hub[j], se=se, key=b))
def support(E, L):  # edge rows: a link from one end to a gene that starts within 5 kb of the other end; and a common gene
    g, s, e = L; n_ = len(E)
    if not len(g): return np.zeros(n_, bool), np.zeros(n_, bool)
    c = E.c.values.astype(str); M = [inc(*(lambda x, y: (x, g[y]))(*join(c, E[f"s{k}"].values, E[f"e{k}"].values, cc[g], s, e)), (n_, n)) for k in (1, 2)]; P_ = [inc(*join(c, E[f"s{k}"].values - W5, E[f"e{k}"].values + W5, cc[:n], tp[:n], tp[:n] + 1), (n_, n)) for k in (1, 2)]; r = np.arange(n_); return both(M[0], r, P_[1], r) | both(M[1], r, P_[0], r), both(M[0], r, M[1], r)
def reverse(E, L):  # links: element within 5 kb of one end and gene start within 5 kb of the other end of one edge
    g, s, e = L; m = len(g)
    if not m or not len(E): return np.zeros(m, bool)
    c = E.c.values.astype(str); A = [inc(*join(cc[g], s, e, c, E[f"s{k}"].values - W5, E[f"e{k}"].values + W5), (m, len(E))) for k in (1, 2)]; B = [inc(*join(cc[:n], tp[:n], tp[:n] + 1, c, E[f"s{k}"].values - W5, E[f"e{k}"].values + W5), (n, len(E))) for k in (1, 2)]; r = np.arange(m); return both(A[0], r, B[1], g) | both(A[1], r, B[0], g)
mult = lambda v: dict(n=len(v), tf1=int((v == 1).sum()), tf2=int((v == 2).sum()), tf3plus=int((v >= 3).sum()), largest=int(v.max()) if len(v) else 0)
if __name__ == "__main__":
    TT = [t for t in P79 if t in inp and os.path.exists(inp[t])]
    with Pool(NC) as p: LK = dict(p.imap_unordered(links, P79, chunksize=1)); ED = pd.concat([x for x in p.imap_unordered(edges, TT, chunksize=1) if x is not None], ignore_index=True)
    UN = {l: [np.concatenate([LK[t][l][k] for t in P79]) for k in range(3)] for l in LS}; UT = {l: np.repeat(np.arange(len(P79)), [len(LK[t][l][0]) for t in P79]) for l in LS}; print("edge rows", len(ED), "TFs", ED.TF.nunique(), {l: len(UT[l]) for l in LS}, flush=True)
    for l in LS:
        S, G = np.zeros(len(ED), bool), np.zeros(len(ED), bool)
        for t, ix in ED.groupby("TF").indices.items(): S[ix], G[ix] = support(ED.iloc[ix], LK[t][l])
        ED[f"same|{l}"], ED[f"gene|{l}"] = S, G; ED[f"any|{l}"], _ = support(ED, UN[l]); print(l, "rows with a same-TF link", S.sum(), flush=True)
    ED["ek"] = np.where(ED.se >= 0, "x" + ED.se.astype(str), ED.key); GRP = {"chr19 super-enhancer hub": ED.se >= 0, "hub edges, all TFs": ED.far & ED.hub, "hub edges, without ETS2 and RBBP4": ED.far & ED.hub & ~ED.TF.isin(["ETS2", "RBBP4"]), "all edges": ED.far, "all edges, without ETS2 and RBBP4": ED.far & ~ED.TF.isin(["ETS2", "RBBP4"])}; F, RV = [], []
    for gn, m in GRP.items():
        q = ED[m]; k = "ek" if gn.startswith("chr19") else "key"; pr = q.groupby([k, "TF"]); nT = q.groupby(k).TF.nunique()
        for l in LS:
            p2 = pr[[f"same|{l}", f"gene|{l}", f"any|{l}"]].max(); e = p2.groupby(level=0).max(); st = p2[f"same|{l}"].groupby(level=0).sum().reindex(nT.index); s_ = e[f"same|{l}"].values; an = e[f"any|{l}"].values & ~s_; gg = e[f"gene|{l}"].values & ~s_ & ~an; gs = e[f"gene|{l}"].values & ~s_; a, b = mult(nT.values), mult(st[st > 0].values); top = st.idxmax() if st.max() > 0 else ""
            nm = ",".join(sorted(p2.loc[top].index[p2.loc[top][f"same|{l}"]])) if top != "" else ""; r = dict(edges=gn, links=l, region_rows=len(q), region_rows_same_TF=int(q[f"same|{l}"].sum()), edge_TF_pairs=len(p2), pairs_supported=int(p2[f"same|{l}"].sum()), distinct_edges=len(e), same_TF=int(s_.sum()), any_TF=int((s_ | an).sum()), share_gene_not_same_TF=int(gs.sum()), same_TF_or_gene=int((s_ | gs).sum()), none_same_TF=int((~s_ & ~gs).sum()), **{f"called_{x}": y for x, y in a.items() if x != "n"}, **{f"supported_{x}": y for x, y in b.items() if x != "n"}, supported_in_edges_of_2plus=int((st[nT >= 2] > 0).sum()), edges_of_2plus=int((nT >= 2).sum()), largest_edge=str(top) if k == "key" else (f"{SEE.label_a[int(top[1:])]} - {SEE.label_b[int(top[1:])]}" if top != "" else ""), largest_TFs=nm)
            F.append(r)
            g, s, en = UN[l]; w = np.ones(len(g), bool) if not gn.startswith("chr19") else (cc[g] == "chr19") & (s >= W0) & (en <= W1) & (tp[g] >= W0) & (tp[g] <= W1); w &= ~np.isin(UT[l], [P79.index(x) for x in ("ETS2", "RBBP4")]) if "without" in gn else True; w &= np.isin(UT[l], [P79.index(x) for x in TT]); g, s, en, ut = g[w], s[w], en[w], UT[l][w]; anyE = reverse(q, (g, s, en)); sm = np.zeros(len(g), bool); far = np.abs((s + en) // 2 - tp[g]) > 25000
            for ti in np.unique(ut): x = np.flatnonzero(ut == ti); sm[x] = reverse(q[q.TF == P79[ti]], (g[x], s[x], en[x]))
            for dn, z in (("all links", np.ones(len(g), bool)), ("links over 25 kb", far)):
                pk = (((s + en) // 2)[z] // 5000) * 100000 + g[z]; u, iv = np.unique(pk, return_inverse=True); ntf = np.array([0] * len(u)); up = np.unique(np.c_[iv, ut[z]], axis=0); ntf = np.bincount(up[:, 0], minlength=len(u)); ps = np.bincount(iv, sm[z], len(u)) > 0; pa = np.bincount(iv, anyE[z], len(u)) > 0
                RV.append(dict(edges=gn, links=l, which=dn, TF_links=int(z.sum()), on_same_TF_edge=int(sm[z].sum()), pct_same_TF=100 * sm[z].mean() if z.any() else np.nan, on_any_TF_edge=int(anyE[z].sum()), pct_any_TF=100 * anyE[z].mean() if z.any() else np.nan, distinct_pairs=len(u), pairs_same_TF=int(ps.sum()), pairs_pct_same_TF=100 * ps.mean() if len(u) else np.nan, pairs_any_TF=int(pa.sum()), pairs_pct_any_TF=100 * pa.mean() if len(u) else np.nan, pairs_1TF=int((ntf == 1).sum()), pairs_2TF=int((ntf == 2).sum()), pairs_3plusTF=int((ntf >= 3).sum()), most_TFs=int(ntf.max()) if len(u) else 0))
    F, RV = pd.DataFrame(F), pd.DataFrame(RV); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 90); print("@@FORWARD"); [print(x.to_string(), "\n") for _, x in F.iterrows()]; print("@@REVERSE"); print(RV.round(2).to_csv(sep="|", index=False)); z = ED[ED.se >= 0]
    Z = z.groupby(["se", "TF"])[[c for c in z if "|" in c]].max().reset_index(); Z.insert(1, "end_a", SEE.label_a.values[Z.se]); Z.insert(2, "end_b", SEE.label_b.values[Z.se]); Z.to_csv(f"{OUTD}/chr19_edge_TF.tsv", sep="\t", index=False); print("@@CHR19 supported"); print(Z[Z[f"same|{LS[0]}"]][["se", "end_a", "end_b", "TF", f"same|{LS[1]}", f"same|{LS[2]}"]].to_string(index=False))
    shutil.copy(XLO, f"{OUTD}/tf_abc_hub_overlap.xlsx")
    with pd.ExcelWriter(f"{OUTD}/tf_abc_hub_overlap.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w: F.to_excel(w, sheet_name="edge_overlap_multiplicity", index=False); RV.round(3).to_excel(w, sheet_name="links_on_edges", index=False); Z.to_excel(w, sheet_name="chr19_edge_TF", index=False)
    print("done")
