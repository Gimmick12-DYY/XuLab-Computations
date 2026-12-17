# m84 (SPEC.md, "Options for the gene list rule"), step 2: current rule, strength top N, strength cutoff and no cut, side by side.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_eval.py").read(); exec(s[:s.index("JB = [(")]); OP = f"{R}/m84_redo/out/rule_options"; V_ = np.load(f"{OP}/scores.npz", allow_pickle=True); assert (V_["tfs"].astype(str) == np.array(TF)).all() and (V_["genes"].astype(str) == M8["genes"].astype(str)).all(); RL, CO = {"chip": {}, "own": {}}, []
def top(a, n, sv):  # the n highest scores per TF; the saved list for 1,000
    if sv is not None: return sv
    M = np.zeros_like(a, bool)
    for i in range(len(a)): rng = np.random.default_rng(20261214 + i); g = np.flatnonzero(a[i] > 0); M[i, g[np.lexsort((rng.random(len(g)), -a[i, g]))][:n]] = True
    return M
for k in RL:
    st = np.where(OK, V_[f"{k}|strength"], 0); sh = np.where(OK, V_[f"{k}|share"], 0); ii = np.array(I) if k == "chip" else np.arange(len(TF)); L_ = RL[k]; L_["(a) current: top 1,000 by share"] = LI[k][RU[0]]
    for n in (200, 500, 1000, 2000): L_[f"(b) strength, top {n:,}"] = top(st, n, LI[k]["within 100 kb"] if n == 1000 else None)
    for n in (500, 1000, 2000):
        v = np.sort(-np.sort(-st[ii], 1)[:, n - 1])[::-1]; c = v[(len(ii) - 1) // 2]  # (number of TFs + 1) / 2 TFs keep n genes or more
        if c <= 0: CO.append(dict(source=NM[k], median_aim=n, cutoff=np.nan, note="median TF has fewer scored genes")); continue
        M = np.zeros_like(OK); M[ii] = st[ii] >= c; L_[f"(c) strength cutoff, median TF {n:,}"] = M; z = M[ii].sum(1); CO.append(dict(source=NM[k], median_aim=n, cutoff=c, TFs=len(ii), smallest=z.min(), median=np.median(z), largest=z.max(), TFs_under_50=int((z < 50).sum()), TFs_over_5000=int((z > 5000).sum())))
    L_["(d) no cut, ABC links"] = sh > 0; L_["(d) no cut, strength above 0"] = st > 0
CO = pd.DataFrame(CO)
def full(M, u, X, seed):
    rng = np.random.default_rng(seed); ii = np.flatnonzero(u & M.any(1)); pl, sm = np.zeros(ND), np.zeros(ND); ob = 0
    for i in ii:
        l = M[i]; n = int(l.sum()); N = int(OK[i].sum()); a = int(X[i].sum()); ob += int((l & X[i]).sum()); pl += rng.hypergeometric(a, N - a, n, ND)
        for b in range(NB): z = BIN[i] == b; w = int((l & z).sum()); x, m = int((z & X[i]).sum()), int(z.sum()); sm += rng.hypergeometric(x, m - x, w, ND) if w else 0
    H, E = np.zeros((len(ii),) * 2), np.zeros((len(ii),) * 2)
    for y, j in enumerate(ii): rt = np.bincount(BIN[j][OK[j]], X[j][OK[j]], NB) / np.bincount(BIN[j][OK[j]], minlength=NB); w = M[ii] & OK[j]; H[:, y] = (w & X[j]).sum(1); E[:, y] = np.where(w, rt[np.maximum(BIN[j], 0)], 0).sum(1)
    r2 = np.random.default_rng(20261214); k = len(ii); pr = [r2.permutation(k) for _ in range(10000)]; ar = np.arange(k); q = np.array([H[p, ar].sum() / E[p, ar].sum() for p in pr]); o = np.trace(H) / np.trace(E); z = M[u].sum(1); z = z[z > 0]; cz = np.array([ZK[d][M & u[:, None]].mean() for d in range(20)]) * 100; f = lambda v: (ob / v.mean(), ob / np.percentile(v, 97.5), ob / np.percentile(v, 2.5)); p_, s_ = f(pl), f(sm)
    return dict(TFs_with_list=k, genes=int(M[ii].sum()), median_genes=float(np.median(z)), smallest=int(z.min()), largest=int(z.max()), TFs_under_50=int((M[u].sum(1) < 50).sum()), TFs_over_5000=int((z > 5000).sum()), hits=ob, precision_pct=100 * ob / M[ii].sum(), recall_pct=100 * ob / X[u].sum(), over_plain=p_[0], plain_low=p_[1], plain_high=p_[2], over_same_expression=s_[0], low=s_[1], high=s_[2], p=(1 + (sm >= ob).sum()) / (ND + 1), knockdown_z2p5_pct=100 * T[M & u[:, None]].mean(), control_cells_z2p5_pct=np.median(cz), control_low=cz.min(), control_high=cz.max(), own_over_swapped=(o / q).mean(), swap_p=(1 + (q >= o).sum()) / 10001)
rows = []
for j, (g, u, k, X, xn) in enumerate((("19 ChIP TFs", u19, "chip", T, "|z| >= 2.5"), ("19 ChIP TFs", u19, "own", T, "|z| >= 2.5"), ("all TFs", ua, "own", T, "|z| >= 2.5"), ("10 usable TFs", u10, "own", FD, "FDR 10 %"))):
    for m, (r, M) in enumerate(RL[k].items()): rows.append(dict(source=NM[k], TFs=g, targets=xn, rule=r, **full(M & OK, u, X, 20263000 + 20 * j + m)))
P = pd.DataFrame(rows); SZ = pd.DataFrame([dict(source=NM[k], TF=TF[i], **{r: int(M[i].sum()) for r, M in RL[k].items()}) for k in RL for i in (I if k == "chip" else range(len(TF)))]); note = pd.DataFrame(dict(note=["Options for the gene list rule. Nothing is replaced.", "share: summed ABC share, as used so far. strength: activity x Hi-C contact summed within 100 kb of the gene start, not divided by the total of the gene.", "Strength cutoff: one value for ChIP-seq, one for our data, set by list size only.", "Ratios: hits over random genes drawn from all tested genes of the TF, 1,000 draws, low and high = 95 % range. Long lists come close to 1 by construction. Earlier tables drew from the genes not on the list.", "Control cells: the same genes in as many non-targeting cells posing as the knockdown, 20 draws.", "own_over_swapped: ratio of the own lists over the ratio with lists swapped between TFs, 10,000 swaps."]))
with pd.ExcelWriter(f"{OP}/list_rule_options_strength_vs_share.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("pooled", P), ("cutoffs", CO), ("genes_per_TF", SZ)): d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[x[0].column_letter], "width", 120 if n == "notes" else 38 if x[0].value == "rule" else 17) for x in ws.columns]
print("@@CUT"); print(CO.round(4).to_csv(sep="|", index=False)); print("@@POOLED"); print(P.round(3).to_csv(sep="|", index=False)); print("done")
