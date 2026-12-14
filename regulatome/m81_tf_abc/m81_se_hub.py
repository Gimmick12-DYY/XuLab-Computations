# m81 amendment 7 (SPEC.md): ABC links at the Figure 3 super-enhancer example hub (chr19:430,001-1,950,000).
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])  # UG, EL, Le, Lg, Ls, elem_of, V, TSSc, TSSp
O = f"{R}/m81_tf_abc/out"; C = f"{R}/../cobinding/results/ourrun_k50_clique_hubs_blacklist_removed"; P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; inp = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp = dict(zip(inp[0], inp[1])); n = len(UG); print("TFs with a clique file", len(inp))
if "CTCF" in inp and not os.path.exists(inp["CTCF"]): print("missing CTCF file")
def reg(v): q = pd.Series(list(v)).str.extract(r"^(.+):(\d+)-(\d+)$"); return q[0].values.astype(str), q[1].values.astype(np.int64), q[2].values.astype(np.int64)
def ov(a, b):  # which intervals of a touch any of b (b merged per chromosome)
    r = np.zeros(len(a[0]), bool)
    for ch in np.unique(b[0]):
        m = np.flatnonzero(a[0] == ch); k = b[0] == ch
        if not len(m): continue
        bs, be = b[1][k], b[2][k]; o = np.argsort(bs, kind="stable"); bs, be = bs[o], np.maximum.accumulate(be[o]); i = np.searchsorted(bs, a[2][m], "left"); r[m] = (i > 0) & (be[np.maximum(i - 1, 0)] > a[1][m])
    return r
EC, ES, EE = EL.chr.values.astype(str), EL.start.values.astype(np.int64), EL.end.values.astype(np.int64); cc = TSSc.astype(str); tp = TSSp.astype(np.int64); D = np.load(f"{O}/tf_abc.npz", allow_pickle=True); L1 = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool);
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W0, W1 = 430000, 1950000; SE = (1248039, 1254347); PAN = "SOX4 NFYA MBD3 E4F1 ZNF507 MLX NME2 DR1 GLYR1 MTF2".split(); SETN = ["Own reads, own peaks", "Own reads, ATAC elements", "Current ABC links"]
def cur(t, a, pc, ps):
    b = np.zeros(len(EL), bool); e = elem_of(pc, ps) if len(pc) else np.array([], int); b[e[e >= 0]] = True; k = b[Le] & (Lg < n); g1, e1, p1 = Lg[k], Le[k], Ls[k].astype(bool); G2, Q2 = [], []
    for ch in np.unique(pc): j = np.flatnonzero(cc == ch); j = j[np.argsort(tp[j], kind="stable")]; m = np.flatnonzero(pc == ch); lo, hi = np.searchsorted(tp[j], ps[m] - 10000), np.searchsorted(tp[j], ps[m] + 10000, "right"); [(G2.extend(j[x:y]), Q2.extend([z] * (y - x))) for z, x, y in zip(m, lo, hi)]
    G2, Q2 = np.array(G2, int), np.array(Q2, int); s0 = set(zip(g1.tolist(), e1.tolist())); new = np.array([(u, v) not in s0 for u, v in zip(G2.tolist(), e[Q2].tolist())], bool) if len(G2) else np.zeros(0, bool); G2, Q2 = G2[new], Q2[new]; g = np.r_[g1, G2]; st_ = np.r_[ES[e1], ps[Q2] - 250]; en_ = np.r_[EE[e1], ps[Q2] + 250]; pr = np.r_[p1, np.zeros(len(G2), bool)]; ok = g < len(L1[a]); g, st_, en_, pr = g[ok], st_[ok], en_[ok], pr[ok]
    assert (np.bincount(g, minlength=n)[:n] > 0).__xor__(L1[a][:n]).sum() == 0, t
    return g, st_, en_, pr
E_ = pd.read_csv(f"{R}/../paper_figures/figure3/source_data/se_hub_edges.tsv", sep="\t", dtype={"a": str, "b": str}); ND = {}; LB = {}; CL = {}
for q in E_.itertuples():
    for i, l, c, r in ((q.a, q.label_a, q.cls_a, q.reg_a), (q.b, q.label_b, q.cls_b, q.reg_b)): ND.setdefault(i, set()).add(tuple(map(int, r.split(":")[1].split("-")))); LB[i] = l; CL[i] = c
ND["SE"].add(SE); IDS = sorted(ND, key=lambda i: min(ND[i])); HT = sorted({t for x in E_.tfs for t in x.split(",")}); TF_ = sorted(set(PAN) | set(HT) | {"RBBP4"}); print("regions", len(IDS), "edges", len(E_), "TFs with an edge", len(HT), "panel TFs without an edge", sorted(set(PAN) - set(HT)), "RBBP4 has an edge", "RBBP4" in HT)
def on(s, e): return np.array([[any(x < b and y > a for a, b in ND[i]) for i in IDS] for x, y in zip(s, e)], bool).reshape(len(s), len(IDS))
gw = np.flatnonzero((cc[:n] == "chr19") & (tp[:n] > W0) & (tp[:n] <= W1)); print("tested genes in the window", len(gw)); LK, PK = {}, {}
for t in TF_:
    a = P79.index(t); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; pc, ps = P.c.values.astype(str), (P.s + P.off).values.astype(np.int64); m = (pc == "chr19") & (ps > W0) & (ps <= W1); PK[t] = on(ps[m] - 250, ps[m] + 250)
    for nm in SETN:
        if nm == SETN[2]: g, s1, e1, pr = cur(t, a, pc, ps)
        else: Z = np.load(f"{O}/links/{t}.{'E-peak' if nm == SETN[0] else 'E-atac'}.A-own.npz"); k = Z["reads"] >= 5; g, s1, e1, pr = [Z[x][k] for x in ("gene", "start", "end", "self_promoter")]
        mid_ = (s1 + e1) / 2; k = (cc[g] == "chr19") & (mid_ > W0) & (mid_ <= W1); LK[t, nm] = dict(all=np.unique(g), g=g[k], s=s1[k], e=e1[k], pr=pr[k].astype(bool) | ((s1[k] - 250 < tp[g[k]]) & (e1[k] + 250 > tp[g[k]])), H=on(s1[k], e1[k]))
ix = {i: j for j, i in enumerate(IDS)}; S, GLs, PT = [], [], []; pct = lambda a, b: 100 * a / b if b else np.nan
for nm in SETN:
    rg = {t: LK[t, nm]["H"].any(0) for t in TF_}; rd = {t: LK[t, nm]["H"][~LK[t, nm]["pr"]].any(0) for t in TF_}; r = dict(link_set=nm, regions=len(IDS))
    for k, T_ in (("panel", PAN), ("hub TFs", HT)): x = np.any([rg[t] for t in T_], 0); y = np.any([rd[t] for t in T_], 0); r |= {f"regions with a link, {k}": x.sum(), f"% regions, {k}": pct(x.sum(), len(x)), f"regions with a link beyond own promoter, {k}": y.sum(), f"% beyond own promoter, {k}": pct(y.sum(), len(y))}
    o1 = o2 = sg = 0; op = 0; l1 = l2 = 0
    for q in E_.itertuples():
        T_ = q.tfs.split(","); A = [(rg[t][ix[q.a]], rg[t][ix[q.b]]) for t in T_]; b1, b2 = any(x or y for x, y in A), any(x and y for x, y in A); o1 += b1; o2 += b2; same = False
        for t in T_: z = LK[t, nm]; same |= bool(set(z["g"][z["H"][:, ix[q.a]]]) & set(z["g"][z["H"][:, ix[q.b]]]))
        sg += same
        if q.on_loop: l1 += b1; l2 += b2
    nl = int(E_.on_loop.sum()); r |= {"edges": len(E_), "% edges, one end or more": pct(o1, len(E_)), "% edges, both ends": pct(o2, len(E_)), "% edges, both ends to the same gene": pct(sg, len(E_)), "edges on loops": nl, "% loop edges, one end or more": pct(l1, nl), "% loop edges, both ends": pct(l2, nl)}
    for k, T_ in (("panel", PAN), ("hub TFs", HT)):
        ne = nh = lk = lh = 0
        for t in T_: z = LK[t, nm]; u = {}; [u.__setitem__((x, y), h) for x, y, h in zip(z["s"], z["e"], z["H"].any(1))]; ne += len(u); nh += sum(u.values()); lk += len(z["g"]); lh += int(z["H"].any(1).sum())
        p_ = sum(len(PK[t]) for t in T_); ph = sum(int(PK[t].any(1).sum()) for t in T_); r |= {f"linked elements in window, {k}": ne, f"on a hub region, {k}": nh, f"% elements on a hub region, {k}": pct(nh, ne), f"links in window, {k}": lk, f"% links from a hub region, {k}": pct(lh, lk), f"peaks in window, {k}": p_, f"% peaks on a hub region, {k}": pct(ph, p_)}
    for k, T_ in (("panel", PAN), ("hub TFs", HT)):
        D_ = {}; DS = {}
        for t in T_:
            z = LK[t, nm]
            for g, h, p in zip(z["g"], z["H"], z["pr"]):
                if h.any(): d = D_.setdefault(g, dict(rg=set(), tf=set(), far=set(), se=set())); w = np.flatnonzero(h); d["rg"] |= set(w); d["tf"].add(t); d["far"] |= set() if p else set(w); d["se"] |= {t} if h[ix["SE"]] else set()
        inw = [g for g in D_ if g in set(gw)]; far = [g for g in inw if D_[g]["far"]]; se = [g for g in inw if D_[g]["se"]]; r |= {f"genes linked from the hub, {k}": len(D_), f"in the window, {k}": len(inw), f"% of window genes, {k}": pct(len(inw), len(gw)), f"% of window genes beyond own promoter, {k}": pct(len(far), len(gw)), f"genes linked from the super-enhancer, {k}": len([g for g in D_ if D_[g]["se"]]), f"window genes linked from the super-enhancer, {k}": len(se), f"% of window genes from the super-enhancer, {k}": pct(len(se), len(gw))}
        GLs += [dict(link_set=nm, TFs=k, gene=UG[g], TSS=tp[g], in_window=g in set(gw), hub_regions=len(D_[g]["rg"]), n_TFs=len(D_[g]["tf"]), TFs_from_super_enhancer=len(D_[g]["se"]), TF_list=",".join(sorted(D_[g]["tf"])), regions=";".join(LB[IDS[w]] for w in sorted(D_[g]["rg"]))) for g in D_]
    S.append(r)
BM = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); bt = list(BM["tfs"].astype(str)); bg = {g: i for i, g in enumerate(BM["genes"].astype(str))}; ug = UG.astype(str)
for t in TF_:
    for nm in SETN:
        z = LK[t, nm]; h = z["H"]; pk = PK[t].any(0); li = h.any(0); hg = np.unique(z["g"][h.any(1)]); c_ = pd.Series({ug[g]: int(h[z["g"] == g].any(0).sum()) for g in hg}, dtype=float).sort_values(ascending=False, kind="stable"); r = dict(TF=t, panel=t in PAN, link_set=nm, regions_with_peak=int(pk.sum()), with_peak_and_link=int((pk & li).sum()), pct_linked=pct((pk & li).sum(), pk.sum()), regions_with_link=int(li.sum()), se_peak=bool(pk[ix["SE"]]), se_link=bool(li[ix["SE"]]), hub_genes=len(hg), top_genes=", ".join(f"{g} ({int(v)})" for g, v in c_.head(5).items()), se_genes=", ".join(ug[g] for g in np.unique(z["g"][h[:, ix["SE"]]])))
        if t in bt:
            i = bt.index(t)
            for k, G_ in (("hub", hg), ("other", np.setdiff1d(z["all"], hg))): j = np.array([bg[ug[g]] for g in G_ if ug[g] in bg], int); j = j[BM["OK"][i][j]]; zz = np.abs(BM["Z"][i][j]); r |= {f"{k}_tested": len(j), f"{k}_z2": int((zz >= 2).sum()), f"{k}_z3": int((zz >= 3).sum())}
            j = [bg[ug[g]] for g in hg if ug[g] in bg]; r["hub_genes_changed_z2"] = ", ".join(f"{ug[g]} {BM['Z'][i][bg[ug[g]]]:+.1f}" for g in hg if ug[g] in bg and BM["OK"][i][bg[ug[g]]] and abs(BM["Z"][i][bg[ug[g]]]) >= 2)
        PT.append(r)
S, GLs, PT = pd.DataFrame(S), pd.DataFrame(GLs).sort_values(["link_set", "TFs", "in_window", "n_TFs", "hub_regions"], ascending=[True, True, False, False, False]), pd.DataFrame(PT); K = PT[PT.panel & PT.hub_tested.notna()].groupby("link_set")[["hub_tested", "hub_z2", "hub_z3", "other_tested", "other_z2", "other_z3"]].sum(); K["hub_pct_z2"], K["other_pct_z2"], K["hub_pct_z3"], K["other_pct_z3"] = 100 * K.hub_z2 / K.hub_tested, 100 * K.other_z2 / K.other_tested, 100 * K.hub_z3 / K.hub_tested, 100 * K.other_z3 / K.other_tested
w_ = PT[PT.panel & PT.hub_tested.notna()].assign(exp=lambda d: d.hub_tested * d.other_z2 / d.other_tested).groupby("link_set").exp.sum(); K["hub_z2_expected_at_each_TFs_own_rate"] = w_
RG = pd.DataFrame([dict(region=LB[i], cls=CL[i], intervals=";".join(f"chr19:{a}-{b}" for a, b in sorted(ND[i])), inside_super_enhancer=i == "SE") | {f"panel TFs linking, {nm}": ",".join(t for t in PAN if LK[t, nm]["H"][:, ix[i]].any()) for nm in SETN} | {"panel TFs with a peak": ",".join(t for t in PAN if PK[t][:, ix[i]].any())} for i in IDS])
with pd.ExcelWriter(f"{O}/tf_abc_hub_overlap.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
    S.set_index("link_set").T.to_excel(w, sheet_name="se_hub_chr19"); K.to_excel(w, sheet_name="se_hub_chr19", startrow=len(S.T) + 3); r = 0
    for d in (PT, RG, GLs): d.to_excel(w, sheet_name="se_hub_chr19_lists", index=False, startrow=r); r += len(d) + 3
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 120)
print(S.set_index("link_set").T.round(2).to_string()); print(K.round(2).T.to_string()); sn = pd.Series([t for t in PAN]); print(PT[PT.panel | (PT.TF == "RBBP4")].drop(columns=["se_genes"]).round(1).to_string(index=False)); print(PT[(PT.link_set == SETN[0]) & PT.panel][["TF", "se_genes"]].to_string(index=False)); x = GLs[(GLs.TFs == "panel")]; print(x[x.link_set == SETN[0]][["gene", "TSS", "in_window", "hub_regions", "n_TFs", "TFs_from_super_enhancer"]].to_string(index=False)); print("window genes not linked from the hub (new)", [g for g in ug[gw] if g not in set(x[x.link_set == SETN[0]].gene)]); print(RG.drop(columns=["intervals"]).to_string(index=False))
iv = [x for x in ND["SE"]]; print("exact intervals inside the super-enhancer", sorted(x for x in iv if x != SE))
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False}); f, ax = plt.subplots(4, 1, figsize=(13, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 2.6, 1.5], hspace=.12))
for a_ in ax: [a_.axvspan(min(x for x, _ in ND[i]) / 1e6 - .002, max(y for _, y in ND[i]) / 1e6 + .002, color="#F3D36B" if i == "SE" else "#D9D9D9", lw=0, alpha=.7, zorder=0) for i in IDS]; a_.set_yticks([])
for a_, nm in ((ax[0], SETN[0]), (ax[1], SETN[2])):
    c_ = {}
    for t in PAN:
        z = LK[t, nm]
        for g, h, p in zip(z["g"], z["H"], z["pr"]):
            if h.any() and not p and g in set(gw): [c_.setdefault((w, g), set()).add(t) for w in np.flatnonzero(h)]
    for (w, g), q in sorted(c_.items(), key=lambda v: (IDS[v[0][0]] == "SE", len(v[1]))): i = IDS[w]; x0 = np.mean([v for y in ND[i] for v in y]) / 1e6; x1 = tp[g] / 1e6; u = np.linspace(0, 1, 60); a_.plot(x0 + (x1 - x0) * u, 4 * u * (1 - u) * abs(x1 - x0) ** .6, color="#B8860B" if i == "SE" else "#D98C1F" if nm == SETN[0] else "#9A9A9A", lw=.4 + .28 * len(q), alpha=.9 if i == "SE" else .45, solid_capstyle="butt")
    a_.set_ylim(0, .85); a_.set_ylabel({SETN[0]: "New links", SETN[2]: "Current links"}[nm], fontsize=14, rotation=0, ha="right", va="center")
for y, t in enumerate(PAN): z = LK[t, SETN[0]]; u = {(a, b): h for a, b, h in zip(z["s"], z["e"], z["H"].any(1))}; [ax[2].plot([(a + b) / 2e6] * 2, [-y - .38, -y + .38], color="#D98C1F" if h else "#9A9A9A", lw=1.6 if h else .8) for (a, b), h in u.items()]
ax[2].set_yticks(range(0, -len(PAN), -1), PAN, fontsize=11, style="italic"); ax[2].tick_params(left=False); ax[2].set_ylim(-len(PAN) + .4, .6); x = GLs[(GLs.TFs == "panel") & (GLs.link_set == SETN[0]) & GLs.in_window].sort_values("n_TFs", ascending=False); pos = [[] for _ in range(4)]
for g in gw: ax[3].plot([tp[g] / 1e6] * 2, [3.7, 4.2], color="#444444", lw=1)
for q in x.itertuples():
    xx = q.TSS / 1e6; wd = .0105 * len(q.gene) + .008
    for l in range(4):
        if all(abs(xx - p) > (wd + w) / 2 for p, w in pos[l]): pos[l].append((xx, wd)); ax[3].text(xx, 3.2 - l, q.gene, ha="center", va="center", fontsize=10, style="italic"); break
ax[3].set_ylim(-.3, 4.4); ax[3].set_xlim(W0 / 1e6, W1 / 1e6); ax[3].set_xlabel("chr19 position (Mb, hg38)", fontsize=14); ax[3].tick_params(labelsize=12); [a_.spines["bottom"].set_visible(False) or a_.tick_params(bottom=False) for a_ in ax[:3]]
f.subplots_adjust(left=.12, right=.99, top=.99, bottom=.09); [f.savefig(f"{O}/../plots/se_hub_chr19_links.{e}", dpi=200) for e in ("png", "pdf")]; print("done")
