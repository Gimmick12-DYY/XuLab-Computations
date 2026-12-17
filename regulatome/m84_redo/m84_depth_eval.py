# m84 (SPEC.md, "Side test: ChIP-seq at our read depth"), step 2: hits of the full-depth and thinned ChIP-seq lists and of ours; also per TF ranges for the strength side test.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_eval.py").read(); exec(s[:s.index("JB = [(")]); OD = f"{R}/m84_redo/out/chip_depth"; W_ = np.load(f"{OD}/lists.npz", allow_pickle=True); assert (W_["genes"].astype(str) == M8["genes"].astype(str)).all(); Q = pd.read_csv(f"{OD}/counts.tsv", sep="\t"); SIX = ["CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777", "ZNF282"]; CELL = {t: "HEK293T (ChIP-exo)" if t == "ZNF282" else "HEK293" for t in SIX}
LAB = {"peak signal": "ChIP-seq, all reads, peak signal as activity", "c": "(c) ChIP-seq, all reads, its own peaks", "d": "(d) ChIP-seq, all reads, peaks called by our rule", "a": "(a) ChIP-seq at our depth, its full-depth peaks", "b": "(b) ChIP-seq at our depth, peaks called at that depth", "ours": "Ours"}
def draws(M, i, X, seed):  # hits and 1,000 random sets of the same expression
    l, q = M & OK[i], OK[i] & ~M; rng = np.random.default_rng(seed); d = np.zeros(ND)
    for b in np.unique(BIN[i][l]): z = BIN[i] == b; n = int((l & z).sum()); w = q & z; x, m = int((w & X[i]).sum()), int(w.sum()); d += rng.hypergeometric(x, m - x, n, ND) if n <= m else rng.binomial(n, x / m if m else X[i][z].mean(), ND)
    return int((l & X[i]).sum()), d, int(l.sum())
def rec(h, d, n): lo, hi = np.percentile(d, (2.5, 97.5)); return dict(genes=n, hits=h, random=d.mean(), ratio=h / d.mean() if d.mean() else np.nan, low=h / hi if hi else np.nan, high=h / lo if lo else np.nan, p=(1 + (d >= h).sum()) / (ND + 1))
def get(v, k, t): return LI["chip"]["within 100 kb"][tl.index(t)] if v == "peak signal" else W_[f"{v}|{k}|{t}"] & OK[tl.index(t)]
R1, R2 = [], []
for xn, X, ts in (("|z| >= 2.5", T, SIX), ("FDR 10 %", FD, ["CTCF"])):
    for v in LAB:
        for k in range(5 if v in "ab" else 1):
            H = []
            for t in ts:
                i = tl.index(t); M = get(v, k, t); h, d, n = draws(M, i, X, 20262900 + i + 100 * k); cz = ZK[:, i][:, M].sum(1); full = get("c", 0, t); q = Q[(Q.TF == t) & (Q.version == v) & (Q.draw == k)]; q = q.iloc[0].to_dict() if len(q) else {}
                R1.append(dict(TF=t, cell=CELL[t], list=LAB[v], v=v, draw=k + 1, targets=xn, **{c: q.get(c) for c in ("reads", "peaks", "elements_usable", "usable_with_peak", "reads_in_peaks_pct", "genes_with_score", "tied_at_cut")}, **rec(h, d, n), knockdown_pct=100 * T[i, M].mean() if n else np.nan, control_cells_pct=100 * np.median(cz) / max(n, 1), control_low=100 * cz.min() / max(n, 1), control_high=100 * cz.max() / max(n, 1), shared_with_full_depth=int((M & full).sum()), shared_with_ours=int((M & get("ours", 0, t)).sum()))); H.append((h, d, n, cz))
            if len(ts) > 1: n = sum(x[2] for x in H); cz = np.sum([x[3] for x in H], 0); R2.append(dict(list=LAB[v], v=v, draw=k + 1, targets=xn, **rec(sum(x[0] for x in H), np.sum([x[1] for x in H], 0), n), control_cells_pct=100 * np.median(cz) / n, control_low=100 * cz.min() / n, control_high=100 * cz.max() / n, knockdown_pct=100 * sum(x[0] for x in H) / n))
R1, R2 = pd.DataFrame(R1), pd.DataFrame(R2)
def summ(D, by):
    g = D.groupby(by, sort=False); o = g[[c for c in ("reads", "peaks", "elements_usable", "usable_with_peak", "reads_in_peaks_pct", "genes", "hits", "random", "ratio", "low", "high", "p", "knockdown_pct", "control_cells_pct", "shared_with_full_depth", "shared_with_ours") if c in D]].median(); o.insert(0, "draws", g.size()); o["ratio_lowest_draw"], o["ratio_highest_draw"] = g.ratio.min(), g.ratio.max(); return o.reset_index()
S2, S1 = summ(R2, ["targets", "list"]), summ(R1, ["targets", "TF", "cell", "list"]); ZT = []
for i in I:
    for k in ("chip", "own"):
        for r in RU[:2]: h, d, n = draws(LI[k][r][i], i, T, 20262950 + i); ZT.append(dict(TF=TF[i], source=NM[k], ranking=r, **rec(h, d, n)))
ZT = pd.DataFrame(ZT); note = pd.DataFrame(dict(note=["Side test. Six TFs with ChIP-seq reads on Longleaf. The current links are not changed.", "All lists: top 1,000 genes by activity x Hi-C contact summed within 100 kb of the gene start. Activity = reads per million in the element, 5 or more reads; only the list 'peak signal' uses the peak signal of the ChIP-seq file.", "Our depth: ChIP-seq reads drawn at random down to the number of reads we have for that TF, 5 draws. Our rule: MACS2 -p 0.01, shift -75, extsize 150, no control, then q of 0.05 or less.", "ratio: hits over random genes of the same control expression (1,000 draws), low and high = 95 % range. Summary sheets: median over the 5 draws, lowest and highest draw.", "control cells: the same genes in as many non-targeting cells posing as the knockdown, 20 draws, % with |z| of 2.5 or more.", "strength_ranking_per_TF: 19 TFs, current and strength ranking, |z| of 2.5 or more."]))
with pd.ExcelWriter(f"{OD}/side_test_chip_thinned_to_our_depth.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("pooled_6_TFs", S2), ("per_TF", S1), ("pooled_every_draw", R2.drop(columns="v")), ("per_TF_every_draw", R1.drop(columns="v")), ("strength_ranking_per_TF", ZT)): d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[x[0].column_letter], "width", 120 if n == "notes" else 46 if x[0].value == "list" else 16) for x in ws.columns]
print("@@POOLED"); print(S2.round(3).to_csv(sep="|", index=False)); print("@@PER_TF"); print(S1.round(3).to_csv(sep="|", index=False)); print("@@STRENGTH")
for t in dict.fromkeys(ZT.TF): print(t, "|", " | ".join(f"{r.source} {'current' if r.ranking.startswith('cur') else 'strength'} {r.hits}/{r.genes} {r.ratio:.2f} ({r.low:.2f}-{r.high:.2f})" for r in ZT[ZT.TF == t].itertuples()))
print("done")
