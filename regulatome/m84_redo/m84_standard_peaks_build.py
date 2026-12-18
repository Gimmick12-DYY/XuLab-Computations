# m84 (SPEC.md, "Added: our peaks at p < 1e-5 and q < 1e-2"): our all-links lists from the peaks that pass both cutoffs; code of m84_histone_build.py, only the peak filter changes.
h_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_histone_build.py").read(); h_ = h_[:h_.index('if __name__ == "__main__":\n')]
def sub(a, b): global h_; assert h_.count(a) == 1, a; h_ = h_.replace(a, b)
sub('def elements(t):', 'def elements(t, std=True):'); sub('usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]', 'usecols=[0, 1, 7, 8, 9], names=["c", "s", "p", "q", "off"]); P = P[(P.p > 5) & (P.q > 2)] if std else P[P.q >= -np.log10(.05)]')
sub('; A["both"] = np.sqrt(a * (K["ac"] + SCALE * K["me3"]))', ''); sub('def build(t):', 'def build(a_):\n    t, std = a_'); sub('elements(t); g, e, d, h', 'elements(t, std); g, e, d, h'); sub('np.savez_compressed(f"{O}/links/{t}.{v}.npz"', 'np.savez_compressed(f"{OS}/{\'standard\' if std else \'check_q05\'}/{t}.{v}.npz"'); i = h_.index('    z = np.load(f"{R}/m81_tf_abc/out/links/'); j = h_.index('print(t, flush=True); return q', i); h_ = h_[:i] + "    " + h_[j:]
exec(h_)
OS = f"{R}/m84_redo/out/binding_histone/links_own_peaks"; [os.makedirs(f"{OS}/{x}", exist_ok=True) for x in ("standard", "check_q05")]; CK = ["E4F1", "PCGF6", "ZNF777"]
if __name__ == "__main__":
    with Pool(min(NC, 6)) as p: HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32); [HIC.__setitem__(g, D) for g, D in p.imap(hic_rows, CHS)]
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01); del g, e, d, h
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250; MK = {"ac": marks(FAC), "me3": marks(FME)}; M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS = list(M8["tfs"].astype(str)); assert (M8["genes"].astype(str) == np.array(UG).astype(str)).all()
    with Pool(NC) as p: Q = p.map(build, [(t, False) for t in CK] + [(t, True) for t in TFS], chunksize=1)
    for t in CK:
        for v in ("own", "ac", "me3"): a, b = np.load(f"{OS}/check_q05/{t}.{v}.npz"), np.load(f"{O}/links/{t}.{v}.npz"); assert len(a["gene"]) == len(b["gene"]) and (a["gene"] == b["gene"]).all() and (a["start"] == b["start"]).all() and np.allclose(a["share"], b["share"]), (t, v)
    print("q 0.05 rule gives the saved links for", CK); L_ = {f"std|{n}": np.zeros((len(TFS), nG), bool) for n in ("only", "ac", "me3")}; W_ = []
    for i, q in enumerate(Q[len(CK):]):
        t = TFS[i]; assert q["TF"] == t; r = dict(TF=t, source="std", elements=q["elements"], elements_with_peak=q["peak_elements"], elements_with_signal=q["elements_with_reads"])
        for n, v in (("only", "own"), ("ac", "ac"), ("me3", "me3")): m = np.zeros(nG, bool); m[np.load(f"{OS}/standard/{t}.{v}.npz")["gene"]] = True; L_[f"std|{n}"][i] = m & M8["OK"][i]; r.update({f"{n}|links": q[f"{v}|links"], f"{n}|genes": int(L_[f"std|{n}"][i].sum()), f"{n}|elements_dropped": q[f"{v}|elements_dropped"], f"{n}|binding_only_links_dropped": q[f"{v}|own_links_dropped"]})
        W_.append(r)
    OB = f"{R}/m84_redo/out/binding_histone"; np.savez_compressed(f"{OB}/lists_standard_peaks.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); W_ = pd.DataFrame(W_); W_.to_csv(f"{OB}/counts_standard_peaks.tsv", sep="\t", index=False); print(W_.to_csv(sep="|", index=False)); print("done")
