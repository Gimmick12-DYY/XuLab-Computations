# m84 (SPEC.md, "Side test: what makes the all links lists long"), step 1: class of the best link per gene under rule C, and gene lists over a grid of share, distance, element and read settings.
import itertools
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def lists(")]); OD = f"{R}/m84_redo/out/why_links"; os.makedirs(OD, exist_ok=True)
CLS = ["own promoter with a peak", "own promoter without a peak", "distal, within 20 kb", "distal, 20 to 100 kb", "distal, 100 kb to 1 Mb", "distal, beyond 1 Mb"]; SHR, DST, ELS, FLR = (.02, .1, .2, .5), (np.inf, 1e6, 1e5, 2e4), ("all", "peaks"), (5, 10, 20); GRID = list(itertools.product(SHR, DST, ELS, FLR))
def share(E, act, use): w = act[E["el"]] * E["C"] * use[E["el"]]; S = np.bincount(E["g"], w, nG); return w / np.where(S[E["g"]] > 0, S[E["g"]], 1)
def detail_(E, act, ok, i, pk, t, src):
    sh = share(E, act, np.ones(len(act))); k = np.flatnonzero(E["keep"] & (sh >= .02) & ok[E["el"]] & OK[i][E["g"]]); g, e, d, s = E["g"][k], E["el"][k], E["d"][k], sh[k]; q = dict(TF=t, source=src, usable_elements=int(ok.sum()), usable_elements_with_peak=int((ok & pk).sum()))
    if not len(k): return dict(q, genes=0), np.zeros(nG, bool)
    near = (E["s"][e] - 1000 <= TS[g]) & (E["e"][e] + 1000 >= TS[g]); c = np.where(near, np.where(pk[e], 0, 1), np.where(d <= 2e4, 2, np.where(d <= 1e5, 3, np.where(d <= 1e6, 4, 5)))); o = np.lexsort((-s, g)); f = o[np.r_[True, g[o][1:] != g[o][:-1]]]; n = len(f); mn = np.full(nG, np.inf); np.minimum.at(mn, g, np.where(near, 0, d)); per_e = np.bincount(e); per_e = per_e[per_e > 0]; per_g = np.bincount(g); per_g = per_g[per_g > 0]
    q.update(genes=n, links=len(k), linked_elements=len(per_e), **{x: int((c[f] == j).sum()) for j, x in enumerate(CLS)}, genes_only_beyond_100kb=int((mn[g[f]] > 1e5).sum()), genes_per_element_median=float(np.median(per_e)), genes_per_element_max=int(per_e.max()), elements_per_gene_median=float(np.median(per_g)), elements_per_gene_max=int(per_g.max()), genes_with_one_element=int((per_g == 1).sum()), genes_top_share_1=int((s[f] >= .9999).sum()), genes_top_share_over_half=int((s[f] > .5).sum())); m = np.zeros(nG, bool); m[g] = True; return q, m
def run(a):
    t, src = a; i = TFS.index(t)
    if src == "chip":
        fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = el(c, p); act = peak_activity(E, S); q, m = detail_(E, act, act > 0, i, has(E, c, p), t, src); print(t, src, flush=True); return t, src, q, m, None
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c, p = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]); P = P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
    E = el(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); act = r / n * 1e6; pk = has(E, c, p); q, m = detail_(E, act, r >= 5, i, pk, t, src); G = np.zeros((len(GRID), nG), bool); sh = {"all": share(E, act, np.ones(len(act))), "peaks": share(E, act, pk.astype(float))}
    for j, (a_, b_, e_, f_) in enumerate(GRID): k = E["keep"] & (sh[e_] >= a_) & (r[E["el"]] >= f_) & (E["d"] <= b_) & (pk[E["el"]] if e_ == "peaks" else True); G[j, E["g"][k]] = True
    print(t, src, flush=True); return t, src, q, m, np.packbits(G & OK[i], axis=1)
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: RS = p.map(run, [(t, "chip") for t in CT] + [(t, "own") for t in TFS], chunksize=1)
    for src, n in (("own", "binding_bc"), ("chip", "chip_seq")): z = np.load(f"{R}/m84_redo/out/list_rule_C_all_links/{n}_lists.npz", allow_pickle=True)["M"]; bad = [x[0] for x in RS if x[1] == src and (x[3] != z[TFS.index(x[0])]).any()]; assert not bad, (src, bad)
    g0 = GRID.index((.02, np.inf, "all", 5)); own = {x[0]: x for x in RS if x[1] == "own"}; G = np.array([own[t][4] for t in TFS]); z = np.load(f"{R}/m84_redo/out/list_rule_C_all_links/binding_bc_lists.npz", allow_pickle=True)["M"]; assert (np.unpackbits(G[:, g0], axis=1)[:, :nG].astype(bool) == z).all(); print("@@CHECK lists equal rule C, ours and ChIP-seq")
    np.savez_compressed(f"{OD}/grid.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), G=G, grid=np.array([[a, b, e == "peaks", f] for a, b, e, f in GRID], float)); pd.DataFrame([x[2] for x in RS]).to_csv(f"{OD}/classes.tsv", sep="\t", index=False); print("done")
