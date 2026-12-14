# m80 (SPEC.md): candidate genes by the pre-written rule; tables of the 3 picked loci for m80_extract.py / m80_plot.py.
import json
from itertools import combinations
from scipy.stats import hypergeom
exec(open("/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/m80_common.py").read())
NSHOW, MAXW, MINW = 12, 150000, 40000; PREF = ["NRF1", "CHAMP1"]
KT, Z = knockdown(); kix = {t: i for i, t in enumerate(KT)}; assert len(KT) == 63
H = np.load(f"{R}/m75_simple_binding_correlation/out/response_halves.npz", allow_pickle=True); assert list(H["tfs"].astype(str)) == KT and (H["genes"].astype(str) == UG).all(); HH = H["H"]
AGR = ((np.sign(HH[0]) == np.sign(Z)) & (np.sign(HH[1]) == np.sign(Z))).sum(0)  # splits (of 20) with both halves on the side of the full z
P_, LK, S = {}, {}, np.zeros((len(TFS79), NG))
for i, t in enumerate(TFS79):
    P_[t] = peaks(t); LK[t] = links(P_[t])
    if len(LK[t]): np.maximum.at(S[i], LK[t].g.values, P_[t].sig.values[LK[t].k.values])
tix = {t: i for i, t in enumerate(TFS79)}; LNK = S > 0; OKz = np.isfinite(Z)
n183 = sum(int((LNK[tix[t]] & OKz[kix[t]]).sum()) for t in KT); print("links, 63 knockdown TFs:", n183); assert n183 == 183470
LN63 = np.array([LNK[tix[t]] for t in KT]) & OKz; RESP = OKz & (np.abs(np.nan_to_num(Z)) >= 2); SUP = LN63 & RESP & (AGR >= 18)
PAIR = pairs(); ED = {t: edges(t) for t in TFS79}; GT, EXO, TSS_ = gtf()
EXC = {c: g.sort_values("s")[["s", "e"]].values for c, g in EXO.groupby("c")}; TSC = {c: np.sort(g.p.values) for c, g in TSS_.groupby("c")}
def exonic(c, p):
    a = EXC.get(c); t = TSC.get(c)
    return bool(((a[:, 0] <= p) & (p < a[:, 1])).any() and np.abs(t - p).min() > 1000)
def sums(t, g): k = LK[t].k.values[LK[t].g.values == g]; return P_[t].iloc[k]
def describe(g):
    name = UG[g]; lk = [t for t in TFS79 if LNK[tix[t], g]]; own = {"HP1": ["CBX1", "CBX3", "CBX5"], "ZUFSP": ["ZUP1"]}
    lk = sorted(lk, key=lambda t: (-S[tix[t], g], t)); show = lk[:NSHOW]; sup = [KT[i] for i in np.flatnonzero(SUP[:, g])]; ss = [t for t in show if t in sup]
    if len(lk) < 8 or not ss: return None
    resp = [KT[i] for i in np.flatnonzero(LN63[:, g] & RESP[:, g])]; N = int(OKz[:, g].sum()); K = int(RESP[:, g].sum()); n = int(LN63[:, g].sum()); k = len(resp)
    ms = [P for P in (sums(t, g) for t in lk)]; ex = [exonic(c, p) for P in ms for c, p in zip(P.c, P.p)]
    z = lambda t: Z[kix[t], g]
    return dict(gene=name, g=g, pref=next((i for i, t in enumerate(PREF) if t in ss), len(PREF)), n_linked_resp=k, n_linked=len(lk), n_linked_with_KD=n, shown=",".join(show), shown_supporting=",".join(ss),
                resp_z="; ".join(f"{t} {z(t):+.2f} ({AGR[kix[t], g]}/20)" for t in sorted(resp, key=lambda t: -abs(z(t)))), linked_resp_pct=100 * k / max(n, 1), unlinked_resp_pct=100 * (K - k) / max(N - n, 1), hyper_p=float(hypergeom.sf(k - 1, N, K, n)), exonic_summit_pct=100 * np.mean(ex))
rows = [r for r in (describe(g) for g in range(NG) if not re.match(r"RP[LS]\d|RPLP|RPSA", UG[g])) if r]; C = pd.DataFrame(rows).sort_values(["pref", "n_linked_resp", "n_linked", "gene"], ascending=[True, False, False, True]).reset_index(drop=True); print("genes passing 1-5:", len(C), "by preference", C.pref.value_counts().to_dict())
def window_(r):
    g = r.g; show = r.shown.split(","); c = TSSc[g]; tss = int(TSSp[g]); pos = np.sort(np.concatenate([sums(t, g).p.values for t in show])); G = GT.get(r.gene); gs, ge = (G["s"], G["e"]) if G and G["c"] == c and G["s"] - 5000 <= tss <= G["e"] + 5000 else (tss, tss)
    a, b = min(gs, tss, pos.min()), max(ge, tss, pos.max()); w = b - a; a, b = a - .05 * w, b + .05 * w
    if b - a < MINW: m = (a + b) / 2; a, b = m - MINW / 2, m + MINW / 2
    if b - a > MAXW:
        st = np.arange(tss - MAXW + 5000, tss - 5000 + 1, 500); n = np.searchsorted(pos, st + MAXW) - np.searchsorted(pos, st); best = st[n == n.max()]; a = best[np.argmin(np.abs(best + MAXW / 2 - tss))]; b = a + MAXW
    return c, int(a), int(b), int(((pos >= a) & (pos < b)).sum()), len(pos)
def layers(r):
    show = r.shown.split(","); c, a, b, nin, ntot = window_(r); arcs = {}
    for t in show:
        E = ED[t]
        if E is None: continue
        m = E[(E.c == c) & (E.m1 >= a) & (E.m2 < b)]
        if len(m): arcs[t] = m
    el = {}
    for t in show:
        P = sums(t, r.g)
        for p, e in zip(P.p, P.el):
            if e >= 0 and a <= p < b: el.setdefault(int(e), set()).add(t)
    pr = {e: [(x, y, PAIR[tuple(sorted((x, y)))]) for x, y in combinations([t for t in show if t in s], 2) if tuple(sorted((x, y))) in PAIR] for e, s in el.items()}; pr = {e: v for e, v in pr.items() if v}
    return dict(c=c, a=a, b=b, summits_in=nin, summits_total=ntot, n_arcs=sum(map(len, arcs.values())), arc_TFs=",".join(arcs), n_pair_elements=len(pr), n_pairs=len({x[:2] for v in pr.values() for x in v})), arcs, pr, el
W = [layers(r) for r in C.itertuples()]; C = pd.concat([C, pd.DataFrame([w[0] for w in W])], axis=1); C["all_layers"] = (C.n_arcs > 0) & (C.n_pair_elements > 0)
C.drop(columns="g").head(30).to_csv(f"{O}/candidates_before_layer_filter.tsv", sep="\t", index=False, float_format="%.4g"); D = C[C.all_layers]; D.drop(columns="g").head(30).to_csv(f"{O}/candidates_top30.tsv", sep="\t", index=False, float_format="%.4g"); D.drop(columns="g").to_csv(f"{O}/candidates_all.tsv", sep="\t", index=False, float_format="%.4g")
print("passing all layers:", len(D), D.pref.value_counts().to_dict())
# background: how often linked vs unlinked TFs respond, over all eligible genes
u = (OKz & ~LN63); print("all 63 TFs x all genes: linked", round(100 * (LN63 & RESP).sum() / LN63.sum(), 2), "% responders; unlinked", round(100 * (u & RESP).sum() / u.sum(), 2), "%")
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 170)
print(D.head(12)[["gene", "pref", "n_linked", "n_linked_with_KD", "n_linked_resp", "linked_resp_pct", "unlinked_resp_pct", "hyper_p", "exonic_summit_pct", "c", "a", "b", "summits_in", "summits_total", "n_arcs", "arc_TFs", "n_pair_elements", "n_pairs"]].round(3).to_string()); print(D.head(12)[["gene", "resp_z"]].to_string()); print(D.head(12)[["gene", "shown", "shown_supporting"]].to_string())
B_ = D[(D.unlinked_resp_pct <= 10) & (D.exonic_summit_pct <= 20)]; B_.drop(columns="g").head(30).to_csv(f"{O}/candidates_setB_top30.tsv", sep="\t", index=False, float_format="%.4g")  # Amendment 1
print("set B candidates", len(B_), "first", B_.gene.head(6).tolist())
PK = []
for set_, r in [("A", r) for r in D.head(3).itertuples()] + [("B", r) for r in B_.head(3).itertuples()]:
    info, arcs, pr, el = W[r.Index]; show = r.shown.split(","); c, a, b = info["c"], info["a"], info["b"]; tss = int(TSSp[r.g])
    lk_ = [dict(tf=t, pos=int(x.p), sig=float(x.sig), el=int(x.el)) for t in show for x in sums(t, r.g).itertuples()]
    allp = [dict(tf=t, pos=int(p)) for t in show for p in P_[t].p.values[(P_[t].c.values == c) & (P_[t].p.values >= a) & (P_[t].p.values < b)]]
    best = max(el, key=lambda e: (len(el[e]), sum(x["sig"] for x in lk_ if x["el"] == e))); med = int(np.median([x["pos"] for x in lk_ if x["el"] == best]))
    PK.append(dict(set=set_, gene=str(r.gene), linked_resp_pct=r.linked_resp_pct, unlinked_resp_pct=r.unlinked_resp_pct, chrom=c, a=a, b=b, tss=tss, shown=show, n_linked=r.n_linked, n_linked_with_KD=r.n_linked_with_KD, n_linked_resp=r.n_linked_resp, supporting=r.shown_supporting.split(","), z={t: (float(Z[kix[t], r.g]) if t in kix and np.isfinite(Z[kix[t], r.g]) else None) for t in show}, agree={t: int(AGR[kix[t], r.g]) for t in show if t in kix}, links=lk_, summits=allp,
                   arcs=[dict(tf=t, m1=int(x.m1), m2=int(x.m2), co=float(x.coaccess)) for t, m in arcs.items() for x in m.itertuples()], elements={str(e): dict(s=int(EL.start[e]), e=int(EL.end[e]), tfs=sorted(s), pairs=pr.get(e, [])) for e, s in el.items()}, zoom=dict(el=best, s=med - 500, e=med + 500, n=len(el[best])),
                   genes=[dict(name=n, **{k: q[k] for k in ("strand", "s", "e", "exons", "cds")}) for n, q in GT.items() if q["c"] == c and q["e"] > a and q["s"] < b]))
json.dump(PK, open(f"{O}/picks.json", "w")); print("picked", [(p["set"], p["gene"]) for p in PK]); print("done")
