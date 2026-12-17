# m84 (SPEC.md, "Choosing the link cutoffs on the ChIP-seq control"), step 2: the setting is picked on ChIP-seq only, then applied to our data; next to rule A and rule C.
import os; from multiprocessing import Pool
w_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_why_links.py").read(); exec(w_[:w_.index("TX = {id(X)")]); ZC = np.load(f"{OD}/grid_chip.npz", allow_pickle=True); assert (ZC["tfs"].astype(str) == np.array(TF)).all(); CGR, CGB = ZC["grid"], ZC["G"]; QN = ZC["quantiles"]; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 1)); u5 = u19 & u10
cl = lambda j: np.unpackbits(CGB[j], axis=1)[:, :NG].astype(bool) & OK
nm_ = lambda a, b, f, e=0: f"share {a:g}, distance {dn[b]}, {int(f)} reads" + (", peaks only" if e else "")
def draws(M, idx, X, seed):  # hits and 1,000 random hits per TF, same expression, all tested genes
    H, S = np.zeros(len(idx), int), np.zeros((len(idx), ND))
    for k, i in enumerate(idx):
        l = M[i]; H[k] = (l & X[i]).sum(); rng = np.random.default_rng(seed + i)
        for b in range(NB): z = BIN[i] == b; w = int((l & z).sum()); x, m = int((z & X[i]).sum()), int(z.sum()); S[k] += rng.hypergeometric(x, m - x, w, ND) if w else 0
    return H, S, M[idx].sum(1)
ix = np.flatnonzero(u19); iu = np.flatnonzero(M_any := lst(0).any(1))
def jobs(a):
    k, j = a
    if k == "chip": M = cl(j); return a, draws(M, ix, T, 20265000 + 100 * j), {"19 ChIP TFs, |z| >= 2.5": full(M, u19, T, 20265100 + j), "5 usable TFs with ChIP-seq, FDR 10 %": full(M, u5, FD, 20265200 + j)}
    M = lst(j); return a, draws(M, iu, T, 20265300 + 100 * j), {"all TFs, |z| >= 2.5": full(M, ua, T, 20265400 + j), "10 usable TFs, FDR 10 %": full(M, u10, FD, 20265500 + j)}
np.seterr(all="ignore")
with Pool(NC) as p: RS = dict((a, (d, r)) for a, d, r in p.imap_unordered(jobs, [("chip", j) for j in range(len(CGR))] + [("own", j) for j in range(nJ)], chunksize=1))
chg = lambda g, n: sum(x != y for x, y in zip(g, n)); CN_ = np.array([chg(g, (.02, np.inf, 5)) for g in CGR]); ON_ = np.array([chg(g, now) for g in GR])
def pick(k, n, keep, need, ch):  # highest lower end of the 95 % range, at least `need` TFs with 50 genes; ties: fewer changes
    s = np.full(n, -1.)
    for j in range(n):
        H, S, z = RS[k, j][0]
        if (z[keep] >= 50).sum() >= need: q = np.percentile(S[keep].sum(0), 97.5); s[j] = H[keep].sum() / q if q > 0 else -1
    return int(np.lexsort((ch, -np.round(s, 6)))[0]), s
K = np.ones(len(ix), bool); J, sc = pick("chip", len(CGR), K, 10, CN_); a, b, f = CGR[J]; print("@@CHOSEN on ChIP-seq:", nm_(a, b, f), "lower end", round(sc[J], 3)); print("top 8 settings on ChIP-seq", [(nm_(*CGR[j]), round(sc[j], 3)) for j in np.argsort(-sc)[:8]])
hh, ss, fold = 0, np.zeros(ND), []
for k in range(len(ix)): v = K.copy(); v[k] = False; j, _ = pick("chip", len(CGR), v, 10, CN_); H, S, z = RS["chip", j][0]; hh += H[k]; ss += S[k]; fold.append(nm_(*CGR[j]))
LOO = dict(hits=int(hh), ratio=hh / ss.mean(), low=hh / np.percentile(ss, 97.5), high=hh / np.percentile(ss, 2.5)); print("@@LEFT OUT: each ChIP TF scored with the setting picked on the other 18", LOO, pd.Series(fold).value_counts().to_dict())
fo = lambda a, b, e, f: int(np.flatnonzero((GR == (a, b, e, f)).all(1))[0]); JO = fo(a, b, 0, f); JP = fo(a, b, 1, f); K2 = np.ones(len(iu), bool); JT, sT = pick("own", nJ, K2, int(np.ceil(len(iu) / 2)), ON_); g = GR[JT]; print("@@TUNED ON OUR RESULT (not a result):", nm_(g[0], g[1], g[3], g[2]), "lower end", round(sT[JT], 3), "| settings with the lower end above 1, ours:", int((sT > 1).sum()), "of", nJ, "| ChIP-seq:", int((sc > 1).sum()), "of", len(CGR))
L_ = {"own": {"C: all links (now)": lst(fo(*now)), "A: strength top 1,000": ML["own"]["A"], "chosen on ChIP-seq": lst(JO), "chosen on ChIP-seq, peaks only": lst(JP), "tuned on our own result": lst(JT)}, "chip": {"C: all links (now)": cl(int(np.flatnonzero((CGR == (.02, np.inf, 5)).all(1))[0])), "A: strength top 1,000": ML["chip"]["A"], "chosen on ChIP-seq": cl(J)}}; assert (L_["own"]["C: all links (now)"] == ML["own"]["C"]).all() and (L_["chip"]["C: all links (now)"] == ML["chip"]["C"]).all()
GG = {"own": [("all TFs", ua, T, "|z| >= 2.5"), ("10 broad TFs", BR, T, "|z| >= 2.5"), ("other TFs", ~BR, T, "|z| >= 2.5"), ("10 usable TFs", u10, FD, "FDR 10 %"), ("10 usable TFs", u10, T, "|z| >= 2.5"), ("19 ChIP TFs", u19, T, "|z| >= 2.5"), ("TFs without ChIP-seq", ~u19, T, "|z| >= 2.5"), ("5 usable TFs with ChIP-seq", u5, FD, "FDR 10 %")], "chip": [("19 ChIP TFs", u19, T, "|z| >= 2.5"), ("5 usable TFs with ChIP-seq", u5, FD, "FDR 10 %")]}
PO = pd.DataFrame([dict(model=NMS[k], TFs=g_, targets=xn, rule=r, **full(M, u, X, 20266000 + 100 * (k == "chip") + 10 * n + m)) for k in L_ for n, (g_, u, X, xn) in enumerate(GG[k]) for m, (r, M) in enumerate(L_[k].items())])
PT = pd.concat([per(M, np.arange(len(TF)) if k == "own" else ix, 20267000 + 100 * m + 50 * (k == "chip"), T).assign(model=NMS[k], rule=r) for k in L_ for m, (r, M) in enumerate(L_[k].items())], ignore_index=True)
def tab(k, G_, n):
    o = []
    for j in range(n):
        g_ = G_[j]; d = dict(share=g_[0], distance=dn[g_[1]], reads=int(g_[-1])) if k == "chip" else dict(share=g_[0], distance=dn[g_[1]], elements="peaks only" if g_[2] else "peaks and promoters", reads=int(g_[3])); r0 = list(RS[k, j][1].values()); d.update(TFs_with_list=r0[0]["TFs_with_list"], smallest=r0[0]["smallest"], median=r0[0]["median_genes"], largest=r0[0]["largest"], genes=r0[0]["genes"], TFs_with_50_genes=int((RS[k, j][0][2] >= 50).sum()), score_for_choice=(sc if k == "chip" else sT)[j])
        for nm, r in RS[k, j][1].items(): d.update({f"{nm} | {x}": r[x] for x in ("genes", "hits", "precision_pct", "recall_pct", "over_same_expression", "low", "high", "p", "control_cells_z2p5_pct", "knockdown_z2p5_pct", "own_over_swapped", "swap_p")})
        o.append(d)
    return pd.DataFrame(o)
TC, TO = tab("chip", CGR, len(CGR)), tab("own", GR, nJ); short = lambda D: D[[c for c in D if "|" not in c or any(c.endswith(x) for x in ("| hits", "| over_same_expression", "| low", "| high", "| own_over_swapped"))]]
print("@@POOLED"); print(PO.round(3).to_csv(sep="|", index=False)); print("@@GRID_CHIP"); print(short(TC).round(3).to_csv(sep="|", index=False)); print("@@GRID_OURS"); print(short(TO).round(3).to_csv(sep="|", index=False)); z = lambda v: "-" if pd.isna(v) else f"{v:.0f}"
for k in L_:
    D = PT[(PT.model == NMS[k]) & (PT.rule == "chosen on ChIP-seq")].sort_values("targets", ascending=False, kind="stable"); print(f"@@PER_TF {NMS[k]} chosen setting: TF targets | genes, hits, matched random median (low-high)"); [print(f"{x.TF} {x.targets} | " + (f"{x.genes}, {x.hits:.0f}, {z(x.random_same_expression_median)} ({z(x.random_low)}-{z(x.random_high)})" if x.genes else "no list")) for x in D.itertuples()]
note = pd.DataFrame(dict(note=["The setting is picked on the 19 ChIP-seq TFs only, knockdown targets |z| of 2.5 or more: the highest lower end of the 95 % range of hits over random genes of the same expression, with 50 genes or more in at least 10 of the 19 TFs. Ties go to the setting with fewer changes.", f"Picked: {nm_(a, b, f)}. It is then used unchanged on our data.", f"Read floor for ChIP-seq: the weakest peaks by signal are removed per TF, {100 * QN[1]:.1f} % for 10 reads and {100 * QN[2]:.1f} % for 20 reads, the same share that these floors remove from our elements with 5 reads or more (median TF).", "Peaks only cannot be picked on ChIP-seq: promoters without a peak have no signal there and give no links. Both versions are shown for our data.", f"Each ChIP TF scored with the setting picked on the other 18: {LOO['ratio']:.2f} ({LOO['low']:.2f}-{LOO['high']:.2f}).", "Tuned on our own result: the same rule used on our data itself, with 50 genes or more in at least half of the TFs. Optimistic by construction, not a result.", "Random: 1,000 draws from all tested genes of the TF. Control cells: 20 draws. Swapped: lists exchanged between TFs, 10,000 times."]))
with pd.ExcelWriter(f"{OD}/why_so_many_links.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
    for n, D in (("selection_rule", note), ("chosen_setting_pooled", PO), ("chosen_setting_per_TF", PT), ("grid_ChIP_seq", TC), ("grid_ours", TO), ("ChIP_seq_signal_floors", pd.read_csv(f"{OD}/chip_floors.tsv", sep="\t"))): D.replace([np.inf, -np.inf], np.nan).round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[x[0].column_letter], "width", 130 if n == "selection_rule" else 30 if x[0].value == "rule" else 17) for x in ws.columns]
np.savez_compressed(f"{OD}/chosen_lists.npz", tfs=np.array(TF), genes=M8["genes"].astype(str), own=L_["own"]["chosen on ChIP-seq"], chip=L_["chip"]["chosen on ChIP-seq"]); print("done")
