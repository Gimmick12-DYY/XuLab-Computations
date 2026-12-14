# m79 (SPEC.md): Stage 1 links among the 79 panel TFs with their attributes and the Perturb-seq mark.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, glob, json
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O79 = f"{R}/m79_tf_network_overview/out"; P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; NODE = {t: [t] for t in P79}; NODE["HP1"] = ["CBX1", "CBX3", "CBX5"]; NODE["ZUFSP"] = ["ZUP1"]; need = [g for v in NODE.values() for g in v]
s = open(f"{R}/m38_link_rules/m38.py").read(); s = s[:s.index("T25 = pd.read_csv")]; k = s.index("; NG = len(UG)"); s = s[:k] + "; UG0 = UG; UG = np.r_[UG, [g for g in need if g not in set(UG)]]" + s[k:]; exec(s)
print("panel genes outside the Perturb-seq universe:", [g for g in need if g not in set(UG0)]); assert GL.tss.notna().all()
m = open(f"{R}/m72_chromhmm_direction/m72_build.py").read(); a = m.index('CL = ["P"'); exec(m[a:m.index("# ATAC and H3K27ac at our binding")])  # pclass
LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score"]); ABCs = LX[LX.TargetGene.isin(gi)]["ABC.Score"].values.astype(float); assert len(ABCs) == len(Le); by = pd.Series(np.arange(len(Le))).groupby(Le).apply(np.array).to_dict()
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = list(F["tfs"].astype(str)); fg = {g: i for i, g in enumerate(F["genes"].astype(str))}; LK = (F["FA"][:, :, 0] > 0) & F["OK"]; Q = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True); BROAD = {"RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"}
CP = pd.read_csv(f"{X}/complex_screen/candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t"); CP = CP[CP.candidate.astype(str) == "True"]; cand = {frozenset(x) for x in zip(CP.tf_a, CP.tf_b)}; nidx = {g: t for t, v in NODE.items() for g in v}
def zof(t, g): return float(F["Z"][TFS.index(t), fg[g]]) if t in TFS and g in fg and F["OK"][TFS.index(t), fg[g]] else np.nan
E, N = [], []; U0 = len(UG0)
for t in P79:
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; own = []; n = len(UG); sig = np.full(n, -1.0); pk = np.full(n, -1); pr = np.zeros(n, bool); di = np.zeros(n, bool); ab = np.zeros(n)
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 6, 8, 9], names=["c", "s", "sig", "q", "off"]) if os.path.exists(f) and os.path.getsize(f) else pd.DataFrame(columns=["c", "s", "sig", "q", "off"]); P = P[P.q >= -np.log10(.05)].reset_index(drop=True)
    if len(P):
        c5, p5, sg = P.c.values.astype(str), (P.s + P.off).values.astype(int), P.sig.values.astype(float); e = elem_of(c5, p5)
        for j in np.flatnonzero(e >= 0):
            r = by.get(e[j])
            if r is None: continue
            g = Lg[r]; pr[g[Ls[r]]] = True; di[g[~Ls[r]]] = True; np.maximum.at(ab, g, ABCs[r]); b = g[sg[j] > sig[g]]; sig[b] = sg[j]; pk[b] = j
        for ch in np.unique(c5):
            if ch not in TB: continue
            tp, ix = TB[ch]; mm = np.flatnonzero(c5 == ch); a_ = np.searchsorted(tp, p5[mm] - 10000); b_ = np.searchsorted(tp, p5[mm] + 10000, side="right")
            for j, aa, bb in zip(mm, a_, b_): g = ix[aa:bb]; b = g[sg[j] > sig[g]]; sig[b] = sg[j]; pk[b] = j
        cls = pclass(c5, p5)[0]
    lk = pk >= 0; assert (lk[:U0] == Q["L"][P79.index(t)]).all(), t
    rank = np.full(n, np.nan); rank[lk] = pd.Series(-sig[lk]).rank(method="first").values; co = cicero(t)[0]
    for u, gs in NODE.items():
        h = [gi[g] for g in gs if lk[gi[g]]]
        if not h: continue
        j = max(h, key=lambda q: sig[q]); g = UG[j]
        if u == t: own.append(g); continue
        z = zof(t, g); mark = "A has no knockdown" if t not in TFS else ("B not measured" if np.isnan(z) else ("up" if z >= 2 else "down" if z <= -2 else "not changed"))
        E.append(dict(source=t, target=u, target_gene=g, link_type="promoter" if pr[j] else "ABC distal" if di[j] else "10 kb", peak_signal=sig[j], peak_rank=int(rank[j]), linked_genes_of_source=int(lk.sum()), abc=ab[j], chromhmm_class=CL[cls[pk[j]]], candidate_pair=frozenset((t, u)) in cand, coordinated_link=bool(co[j]), z=z, call=mark, source_broad=t in BROAD))
    N.append(dict(TF=t, broad=t in BROAD, has_knockdown=t in TFS, binds_own_gene=bool(own), peaks=len(P), linked_genes=int(lk.sum())))
E, N = pd.DataFrame(E), pd.DataFrame(N); E.to_csv(f"{O79}/edges_all.tsv", sep="\t", index=False)
# reference: all ordered pairs with a measured z
pz = np.array([[zof(t, g) for u, v in NODE.items() if u != t for g in v[:1]] for t in TFS]).ravel(); pz = pz[np.isfinite(pz)]; print(f"all ordered pairs with a z: {len(pz)}, changed {100 * np.mean(np.abs(pz) >= 2):.1f} %")
FI = {"all": E.source == E.source, "promoter": E.link_type == "promoter", "top 100": E.peak_rank <= 100, "top 300": E.peak_rank <= 300, "non-broad sources": ~E.source_broad}
FI |= {"promoter + top 100": FI["promoter"] & FI["top 100"], "promoter + top 300": FI["promoter"] & FI["top 300"], "promoter + non-broad": FI["promoter"] & FI["non-broad sources"], "promoter + top 300 + non-broad": FI["promoter"] & FI["top 300"] & FI["non-broad sources"], "top 100 + non-broad": FI["top 100"] & FI["non-broad sources"], "top 300 + non-broad": FI["top 300"] & FI["non-broad sources"]}
C = []
for n, k in FI.items(): q = E[k]; m_ = q.call.isin(["up", "down", "not changed"]); C.append(dict(filter=n, edges=len(q), sources=q.source.nunique(), targets=q.target.nunique(), **{c: int((q.link_type == c).sum()) for c in ("promoter", "ABC distal", "10 kb")}, **{c: int((q.call == c).sum()) for c in ("up", "down", "not changed", "B not measured", "A has no knockdown")}, changed_share=100 * q.call.isin(["up", "down"]).sum() / max(m_.sum(), 1)))
C = pd.DataFrame(C); order = ["top 100", "promoter + top 300", "promoter + non-broad", "top 300"]; ok = [n for n in order if 150 <= FI[n].sum() <= 400]; pick = ok[0] if ok else min(FI, key=lambda n: abs(FI[n].sum() - 275)); print("filter for the figure:", pick)
K = E[FI[pick]].copy(); K.to_csv(f"{O79}/edges_figure.tsv", sep="\t", index=False)
for nm, q in (("all", E), ("figure", K)): N[f"in_degree_{nm}"] = N.TF.map(q.target.value_counts()).fillna(0).astype(int); N[f"out_degree_{nm}"] = N.TF.map(q.source.value_counts()).fillna(0).astype(int)
N.to_csv(f"{O79}/nodes.tsv", sep="\t", index=False); C.to_csv(f"{O79}/filter_counts.tsv", sep="\t", index=False); json.dump({"filter": pick}, open(f"{O79}/filter.json", "w"))
with pd.ExcelWriter(f"{O79}/tf_network_overview.xlsx") as w: [d.to_excel(w, sheet_name=n, index=False) for n, d in (("filter_counts", C), ("nodes", N), ("edges_figure", K), ("edges_all", E))]
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 40); print(C.round(1).to_string(index=False)); print(N.to_string(index=False)); print("ChromHMM", E.chromhmm_class.value_counts().to_dict(), "candidate", int(E.candidate_pair.sum()), "coordinated", int(E.coordinated_link.sum())); print("done")
