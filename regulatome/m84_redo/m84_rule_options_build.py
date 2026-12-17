# m84 (SPEC.md, "Options for the gene list rule"), step 1: per gene strength score within 100 kb and summed share, ChIP-seq (19 TFs) and own reads (77 TFs).
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); i0, i1 = s1_.index("def lists("), s1_.index("def run1(a):"); exec(s1_[:i0]); OUT = f"{R}/m84_redo/out/rule_options"; os.makedirs(OUT, exist_ok=True)
def lists(E, act, ok_el, i, pk):  # in place of the top 1,000 lists: the scores themselves
    w = act[E["el"]] * E["C"]; k0 = E["keep"] & ok_el[E["el"]]; S = np.bincount(E["g"], w, nG); sh = w / np.where(S[E["g"]] > 0, S[E["g"]], 1); k, q = k0 & (E["d"] <= 1e5), k0 & (sh >= .02); return dict(strength=np.where(OK[i], np.bincount(E["g"][k], w[k], nG), 0), share=np.where(OK[i], np.bincount(E["g"][q], sh[q], nG), 0)), {}
exec(s1_[i1:s1_.index('if __name__ == "__main__":')])
if __name__ == "__main__":
    setup(); o = {f"{s}|{k}": np.zeros((len(TFS), nG)) for s in ("chip", "own") for k in ("strength", "share")}
    with Pool(min(NC, 6)) as p:
        for t, src, d, _ in p.imap_unordered(run1, [(t, "chip") for t in CT] + [(t, "own") for t in TFS]):
            for k, a in d.items(): o[f"{src}|{k}"][TFS.index(t)] = a
    Z_ = np.load(f"{R}/m84_redo/out/strength_ranking/lists.npz")
    for s in ("chip", "own"):  # the saved strength lists must sit on top of these scores
        for i in range(len(TFS)):
            M = Z_[f"{s}|within 100 kb"][i]; a = o[f"{s}|strength"][i]; assert not M.any() or (M.sum() == min(1000, (a > 0).sum()) and a[M].min() >= a[~M].max() - 1e-12), (s, TFS[i])
    np.savez_compressed(f"{OUT}/scores.npz", tfs=np.array(TFS), genes=np.array(UG), **o); print("done")
