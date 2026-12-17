# m84 (SPEC.md, "Stage 1 under two list rules"), step 1: gene lists under rule A (strength within 100 kb, top 1,000) and rule C (all ABC links), own reads (77 TFs) and ChIP-seq (19 TFs), with the strongest element per gene.
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); i0, i1 = s1_.index("def lists("), s1_.index("def run1(a):"); exec(s1_[:i0]); OUT = f"{R}/m84_redo/out"; AD, CD = f"{OUT}/list_rule_A_strength_top1000", f"{OUT}/list_rule_C_all_links"; [os.makedirs(x, exist_ok=True) for x in (AD, CD)]; SN = np.array(UG).astype(str)
def table(E, act, i, k, v, order):  # kept pairs k with values v; order: gene -> rank order
    g, e, d = E["g"][k], E["el"][k], E["d"][k]; a = np.bincount(g, v, nG); o = np.lexsort((-v, g)); f = o[np.r_[True, g[o][1:] != g[o][:-1]]] if len(o) else o; top = np.full(nG, -1); top[g[f]] = f; n = np.bincount(g, minlength=nG); gg = order(a, act, g, e); t = top[gg]
    return pd.DataFrame(dict(TF=TFS[i], gene=SN[gg], score=a[gg], rank=np.arange(1, len(gg) + 1), elements=n[gg], top_element_chrom=E["c"][e[t]], top_element_start=E["s"][e[t]], top_element_end=E["e"][e[t]], top_element_share_of_score=v[t] / a[gg], distance=d[t].astype(int)))
def lists(E, act, ok_el, i, pk):
    w = act[E["el"]] * E["C"]; k0 = E["keep"] & ok_el[E["el"]]; S = np.bincount(E["g"], w, nG); sh = w / np.where(S[E["g"]] > 0, S[E["g"]], 1)
    def oa(a, act, g, e): x = np.flatnonzero((a > 0) & OK[i]); r = np.random.default_rng(SEED + i); return x[np.lexsort((r.random(len(x)), -a[x]))][:TOPN]
    def oc(a, act, g, e): mx = np.zeros(nG); np.maximum.at(mx, g, act[e]); x = np.flatnonzero((a > 0) & OK[i]); r = np.random.default_rng(SEED + i); return x[np.lexsort((r.random(len(x)), -mx[x], -np.round(a[x], 6)))]
    ka, kc = np.flatnonzero(k0 & (E["d"] <= 1e5) & (w > 0)), np.flatnonzero(k0 & (sh >= .02)); return dict(A=table(E, act, i, ka, w[ka], oa), C=table(E, act, i, kc, sh[kc], oc)), {}
exec(s1_[i1:s1_.index('if __name__ == "__main__":')])
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: RS = p.map(run1, [(t, "chip") for t in CT] + [(t, "own") for t in TFS], chunksize=1)
    ST = np.load(f"{OUT}/strength_ranking/lists.npz"); SC = np.load(f"{OUT}/rule_options/scores.npz"); ix = {g: j for j, g in enumerate(SN)}; assert len(ix) == nG
    for src, nm in (("own", "binding_bc"), ("chip", "chip_seq")):
        for r, d in (("A", AD), ("C", CD)):
            T_ = pd.concat([x[2][r] for x in RS if x[1] == src], ignore_index=True); M = np.zeros((len(TFS), nG), bool); M[[TFS.index(t) for t in T_.TF], [ix[g] for g in T_.gene]] = True
            ref = ST[f"{src}|within 100 kb"] if r == "A" else (SC[f"{src}|share"] > 0); bad = [TFS[i] for i in range(len(TFS)) if (M[i] != ref[i]).any()]; assert not bad, (src, r, bad); z = M.sum(1); print(nm, r, "rows", len(T_), "TFs", int((z > 0).sum()), "median list", np.median(z[z > 0]), flush=True)
            T_.to_csv(f"{d}/{nm}_gene_lists.tsv.gz", sep="\t", index=False, float_format="%.6g"); np.savez_compressed(f"{d}/{nm}_lists.npz", tfs=np.array(TFS), genes=np.array(UG), M=M)
    print("done")
