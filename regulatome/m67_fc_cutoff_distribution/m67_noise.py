# m67 (SPEC.md part 4): noise reference. Per knockdown unit, 10 draws of control (non-targeting) cells with the unit's number of cells per GEM; fold change of the drawn cells against the remaining controls of the same GEMs (GEM-weighted as m50), units combined per TF as m57.
import glob, os, sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, scipy.sparse as sp
FIN = "finish" in sys.argv
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"
if not FIN:
    import pyarrow.parquet as pq
    A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = f"{R}/m23_sgrna_top25/out/matrices"; B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"
    gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
    gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
    fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
    CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own]; sel = {(int(g), b): (t, gt) for g, b, t, gt in zip(CS.gem, CS.cell_barcode, CS.gene_target, CS.guide_target)}
    Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
    NTCX, CNT, NN, DET = [], {}, [], np.zeros(G)
    for gi, f in enumerate(fs):
        t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
        sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
        for r in np.flatnonzero(ok & ~ntc):
            k = sel.get((gi, o.cell_barcode.iat[r]))
            if k is None: continue
            u = (k[0], k[1] if k[0] in dual else "."); CNT.setdefault(u, np.zeros(len(fs), int))[gi] += 1
        a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
        X_ = sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G))[ntc]; tc = o.total_counts.values[ntc].astype(np.float32)
        C_ = (sp.diags(1e4 / tc) @ X_).tocsr(); NTCX.append(C_); NN.append(C_.shape[0]); DET += np.asarray((C_ > 0).sum(0)).ravel()
        print(os.path.basename(f), C_.shape[0], flush=True); del t, o, X_
    det = DET / sum(NN); cg = np.flatnonzero((det >= .01) & (sym != ".")); assert (sym[cg].astype(str) == FU["genes"].astype(str)).all()
    NTCX = [m[:, cg].tocsr() for m in NTCX]; SUM = [np.asarray(m.sum(0)).ravel() for m in NTCX]
    units = FU["units"].astype(str); keys = {}
    for g in sorted({k[0] for k in CNT}):
        ks = sorted(k for k in CNT if k[0] == g)
        for c, k in enumerate(ks): keys[f"{g}|construct{c + 1}" if g in dual else f"{g}|all"] = k
    assert all(int(CNT[keys[u]].sum()) == int(n) for u, n in zip(units, FU["cells"])), "cell counts differ from m50"
    ND = 10; NOISE = np.zeros((ND, len(TFS), NGn)); rng = np.random.default_rng(20261209); capped = 0
    for r in range(ND):
        D_ = {}
        for k, u in enumerate(units):
            ng = CNT[keys[u]]; n = ng.sum(); dsum = np.zeros(len(cg)); rmean = np.zeros(len(cg))
            for gi in np.flatnonzero(ng):
                m = min(int(ng[gi]), NN[gi] - 1); capped += int(ng[gi] - m)
                idx = rng.choice(NN[gi], size=m, replace=False); ds = np.asarray(NTCX[gi][idx].sum(0)).ravel()
                dsum += ds * (ng[gi] / m); rmean += ng[gi] * (SUM[gi] - ds) / (NN[gi] - m)
            kd = dsum / n; ref = rmean / n
            t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); a[mc] = np.log2((kd[ci] + .1) / (ref[ci] + .1)); D_.setdefault(t, []).append(a)
        NL_ = np.nan_to_num(np.vstack([np.mean(D_[t], 0) for t in TFS])); NL_[~OK] = 0; NOISE[r] = NL_; print("draw", r, flush=True)
    print("cells capped (GEM had fewer controls than knockdown cells):", capped, flush=True)
    np.savez_compressed(f"{O}/noise_draws.npz", noise_lfc=NOISE.astype(np.float32), tfs=TFS); sys.exit(0)
NOISE = np.load(f"{O}/noise_draws.npz")["noise_lfc"].astype(float); assert (np.load(f"{O}/noise_draws.npz")["tfs"].astype(str) == TFS).all()
CUTS = [1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0]
rows, PT = [], {"TF": TFS}
for c in CUTS + ["literal"]:
    up = (NOISE >= np.log2(1.5 if c == "literal" else c)) & OK; dn = (NOISE <= (-1 if c == "literal" else -np.log2(c))) & OK
    nu, nd = up.sum(2), dn.sum(2)  # draws x TFs
    for d, v in (("up", nu), ("down", nd), ("either", nu + nd)):
        md = np.median(v, 1)
        rows.append({"cutoff": "literal 50 %" if c == "literal" else f"{c}x", "direction": d, "chance: per TF median (median of 10 draws)": float(np.median(md)), "chance: per TF median, range over draws": f"{md.min():g}-{md.max():g}",
                     "chance: total targets (mean of 10 draws)": float(v.sum(1).mean()), "chance: share of all pairs %": 100 * v.sum(1).mean() / OK.sum()})
        PT[f"chance {d} {c}"] = np.median(v, 0)
N = pd.DataFrame(rows); pd.set_option("display.width", 250); print(N.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None)
sm = S["summary"].copy(); sm["_d"] = sm.direction.str.split(" ").str[0].replace({"up": "up", "down": "down"}); sm.loc[sm.direction.str.contains(" or "), "_d"] = "either"
sm = sm.merge(N.rename(columns={"direction": "_d"}), on=["cutoff", "_d"], how="left").drop(columns="_d")
S["summary"] = sm; S["per_TF_counts"] = S["per_TF_counts"].merge(pd.DataFrame(PT), on="TF", how="left")
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, k, index=False)
# figure with chance bars
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
m = np.load(f"{O}/median_up_down.npy"); ch = np.array([[N[(N.cutoff == f"{c}x") & (N.direction == d)]["chance: per TF median (median of 10 draws)"].iloc[0] for d in ("up", "down")] for c in CUTS])
for mode in ("slide", "paper"):
    P = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "axes.linewidth": 0.9})
    f, a = plt.subplots(figsize=(12.9, 5.9) if sl else (7.2, 2.6)); f.subplots_adjust(left=0.08, right=0.99, bottom=0.14 if sl else 0.18, top=0.93)
    x = np.arange(len(CUTS)); w = 0.2; fs = 12 if sl else 5; top = max(m.max(), ch.max())
    for v, col, off, nm in ((m[:, 0], "#C8553D", -1.5 * w, "up"), (ch[:, 0], "#BDBDBD", -0.5 * w, "control cells (chance)"), (m[:, 1], "#3B6FB6", 0.5 * w, "down"), (ch[:, 1], "#BDBDBD", 1.5 * w, None)):
        a.bar(x + off, v, width=w, color=col, label=nm)
        for xi, vi in zip(x + off, v): a.text(xi, vi + top * 0.012, f"{int(round(vi)):,}", ha="center", va="bottom", rotation=90, fontsize=fs, color=P.neutral.ink)
    a.set_xticks(x); a.set_xticklabels([f"{c:g}x" for c in CUTS]); a.set_xlim(-0.6, len(CUTS) - 0.4); a.set_ylim(0, top * 1.15)
    a.set_xlabel("fold-change cutoff (up ≥ cutoff, down ≤ 1/cutoff)"); a.set_ylabel("median number of target genes per TF"); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}")); a.legend(frameon=False)
    for e in ("png", "pdf", "svg"): f.savefig(f"{B}/plots/median_targets_per_TF_by_fc_cutoff_with_noise_{mode}.{e}", dpi=300 if sl else 600)
    plt.close(f)
print("done", flush=True)
