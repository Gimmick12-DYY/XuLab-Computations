# m82 (SPEC.md): all-cell benchmark files and Stage 1 scored on them.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])
OUT = f"{R}/m82_all_cell_benchmark/out"; os.makedirs(OUT, exist_ok=True); FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; D = np.load(f"{R}/m78_cell_selection_check/out/selections.npz", allow_pickle=True); P = list(D["tfs"].astype(str)); assert (D["genes"].astype(str) == np.array(UG).astype(str)).all()
use = np.flatnonzero(np.isfinite(D["z|all"]).any(1)); TFS = np.array(P)[use]; Z = D["z|all"][use].astype(np.float32); OK = np.isfinite(Z); NT, NGn = Z.shape; assert NT == 77; Z0 = np.nan_to_num(Z)
S = pd.read_csv(f"{R}/m6_improve/split_v1.tsv", sep="\t").set_index("tf")["set"].to_dict(); S["ZNF367"] = "development"; SET = np.array([S[t] for t in TFS]); pd.DataFrame(dict(tf=TFS, set=SET, source=np.where(TFS == "ZNF367", "m82 rule", "split_v1"))).to_csv(f"{OUT}/split_v2.tsv", sep="\t", index=False)
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); T63 = F["tfs"].astype(str); in63 = np.isin(TFS, T63); i63 = np.array([list(TFS).index(t) for t in T63]); LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score"]); SCO = LX[LX.TargetGene.isin(gi)]["ABC.Score"].values.astype(float); assert len(SCO) == len(Le)
def one(t):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; ab = np.zeros(NGn)
    if os.path.exists(f) and os.path.getsize(f):
        Q = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); Q = Q[Q.q >= -np.log10(.05)]
        if len(Q): e = elem_of(Q.c.values.astype(str), (Q.s + Q.off).values); b = np.zeros(NE, bool); b[e[e >= 0]] = True; ab = np.bincount(Lg[b[Le]], SCO[b[Le]], NGn)
    X = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); p = np.where(X.st.values == "+", X.s.values, X.e.values - 1); c = X.c.astype(str).values; n = np.zeros((2, NGn), np.int64)
    for ch in np.unique(TSSc):
        x = np.sort(p[c == ch]); g = np.flatnonzero(TSSc == ch); T_ = TSSp[g].astype(np.int64)
        for k, w in enumerate((10000, 50000)): n[k, g] = np.searchsorted(x, T_ + w, "right") - np.searchsorted(x, T_ - w, "left")
    return ab, n, len(X)
def swaps(a):
    rows0, name = a; rows = rows0[LINK[rows0].any(1)]; rng = np.random.default_rng(20261211); k = len(rows); S_ = [np.flatnonzero(LINK[j]) for j in rows]; out = []
    def trade():
        a, b = rng.choice(k, 2, replace=False); x, y = S_[a], S_[b]; ao = np.setdiff1d(x, y, assume_unique=True); bo = np.setdiff1d(y, x, assume_unique=True)
        if not len(ao) or not len(bo): return
        ab = np.intersect1d(x, y, assume_unique=True); pool = np.concatenate([ao, bo]); rng.shuffle(pool); S_[a] = np.sort(np.concatenate([ab, pool[:len(ao)]])); S_[b] = np.sort(np.concatenate([ab, pool[len(ao):]]))
    for _ in range(20000): trade()
    for _ in range(1000):
        for _ in range(300): trade()
        out.append([[T[c][j, S_[a]].sum() for a, j in enumerate(rows)] for c in (2, 3)])
    W = np.zeros((1000, 2, NT)); W[:, :, rows] = np.array(out); return W
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: r = p.map(one, TFS, chunksize=1)
    ABC = np.stack([x[0] for x in r]) * OK; RD = np.stack([x[1] for x in r]); NR = np.array([x[2] for x in r]); LINK = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool)[use] & OK
    C75 = np.load(f"{R}/m75_simple_binding_correlation/out/binding_counts.npz", allow_pickle=True)["X"]; assert (RD[i63][:, 0] == C75[:, 1]).all() and (RD[i63][:, 1] == C75[:, 2]).all(); OK6 = F["OK"]; L6 = (F["FA"][:, :, 0] > 0) & OK6; assert ((LINK[i63] & OK6) == (L6 & OK[i63])).all(); a6 = F["FA"][:, :, list(F["abc_names"].astype(str)).index("abc_sum")]; print("checks: links and reads equal; summed ABC, largest difference", np.abs(ABC[i63] - a6)[OK6 & OK[i63]].max(), "; pairs tested in only one benchmark", int((OK6 != OK[i63]).sum()), flush=True)
    np.savez_compressed(f"{OUT}/benchmark_all_cells.npz", tfs=TFS, genes=UG, Z=Z, OK=OK, tf_set=SET, in_63=in63, links=LINK, abc_sum=ABC.astype(np.float32), reads_10kb=RD[:, 0], reads_50kb=RD[:, 1], reads=NR)
    pd.DataFrame(Z, TFS, UG).rename_axis("TF").round(4).to_csv(f"{OUT}/benchmark_all_cells_z.tsv.gz", sep="\t"); i, j = np.nonzero(OK & (np.abs(Z0) >= 2)); pd.DataFrame(dict(TF=TFS[i], gene=np.array(UG)[j], z=Z0[i, j].round(3), direction=np.where(Z0[i, j] > 0, "up", "down"))).to_csv(f"{OUT}/benchmark_all_cells_targets_z2.tsv.gz", sep="\t", index=False)
    T = {c: OK & (np.abs(Z0) >= c) for c in (2, 3)}; Z25 = np.nan_to_num(F["Z"]); T25 = {c: OK6 & (np.abs(Z25) >= c) for c in (2, 3)}; rows = []; GR = {"77 TFs": np.arange(NT), "63 TFs": np.flatnonzero(in63)}
    with Pool(2) as p: WW = dict(zip(GR, p.map(swaps, [(v, k) for k, v in GR.items()])))
    for gn, I in GR.items():
        for sn, m in (("all", np.ones(NT, bool)), ("development", SET == "development"), ("held out", SET == "heldout"), ("TFs with links", LINK.any(1))):
            q = I[m[I]]
            for k, c in enumerate((2, 3)): h = int((LINK & T[c])[q].sum()); l = int(LINK[q].sum()); t = int(T[c][q].sum()); u = WW[gn][:, k, q].sum(1); rows.append(dict(benchmark="all cells", TFs=gn, set=sn, n_TFs=len(q), cutoff=c, links=l, targets=t, in_both=h, precision=100 * h / l, recall=100 * h / t, base_rate=100 * t / OK[q].sum(), swap_mean=u.mean(), observed_over_swap=h / u.mean(), p=(1 + (u >= h).sum()) / 1001))
    S6 = F["tf_set"].astype(str)
    for sn, m in (("all", np.ones(63, bool)), ("development", S6 == "development"), ("held out", S6 == "heldout")):
        for c in (2, 3): h = int((L6 & T25[c])[m].sum()); l = int(L6[m].sum()); t = int(T25[c][m].sum()); rows.append(dict(benchmark="top 25 % (side)", TFs="63 TFs", set=sn, n_TFs=int(m.sum()), cutoff=c, links=l, targets=t, in_both=h, precision=100 * h / l, recall=100 * h / t, base_rate=100 * t / OK6[m].sum()))
    A = pd.DataFrame(rows); n = LINK.sum(1); h = (LINK & T[2]).sum(1); t = T[2].sum(1); B_ = pd.DataFrame(dict(TF=TFS, set=SET, in_63=in63, links=n, targets=t, targets_up=(T[2] & (Z0 > 0)).sum(1), in_both=h, precision=100 * h / np.where(n, n, np.nan), recall=100 * h / np.where(t, t, np.nan), base_rate=100 * t / OK.sum(1))); B_["precision_over_base"] = B_.precision / B_.base_rate; nn = B_[B_.links > 0]; print("TFs with precision above base rate:", int((nn.precision > nn.base_rate).sum()), "of", len(nn), "; median ratio", nn.precision_over_base.median())
    with pd.ExcelWriter(f"{OUT}/stage1_all_cells.xlsx") as w: A.to_excel(w, sheet_name="stage1_pooled", index=False); B_.to_excel(w, sheet_name="stage1_per_TF", index=False); pd.read_csv(f"{OUT}/split_v2.tsv", sep="\t").to_excel(w, sheet_name="split_v2", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40); print(A.round(3).to_string(index=False)); print(B_.round(2).to_string(index=False)); print("done")
