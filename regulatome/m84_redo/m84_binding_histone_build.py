# m84 (SPEC.md, "Binding x histone marks, all links, no top-gene cut"), step 1: all-links lists. Ours from the saved links of m84_histone_build.py; ChIP-seq ABC of m85 with activity sqrt(ChIP signal x mark reads per million).
import os; s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def lists(")]); h_ = open(f"{R}/m84_redo/m84_histone_build.py").read(); exec(h_[h_.index("def marks(f):"):h_.index("def elements(t):")]); HV = f"{R}/m84_redo/out/histone_variants"; OUT = f"{R}/m84_redo/out/binding_histone"; os.makedirs(OUT, exist_ok=True); RC = f"{R}/m84_redo/out/list_rule_C_all_links"
FM = {"ac": f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", "me3": f"{HV}/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"}
def chip(t):
    fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; E = el(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); a = peak_activity(E, S); i = TFS.index(t); o, q = {}, dict(TF=t, source="chip", elements=len(a), elements_with_signal=int((a > 0).sum())); L0_ = None
    for v in ("only", "ac", "me3"):
        act = a if v == "only" else np.sqrt(a * rpm(v, E["c"], E["s"], E["e"])); w = act[E["el"]] * E["C"]; S_ = np.bincount(E["g"], w, nG); sh = w / np.where(S_[E["g"]] > 0, S_[E["g"]], 1); k = E["keep"] & (sh >= .02) & (act[E["el"]] > 0); m = np.zeros(nG, bool); m[E["g"][k]] = True; o[v] = m & OK[i]; L0_ = k if v == "only" else L0_; q.update({f"{v}|links": int(k.sum()), f"{v}|genes": int(o[v].sum()), f"{v}|elements_dropped": int(((a > 0) & (act == 0)).sum()), f"{v}|binding_only_links_dropped": int((L0_ & (act[E["el"]] == 0)).sum())})
    print(t, flush=True); return t, o, q
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}; print({m: x[2] for m, x in MK.items()}, "reads", flush=True)
    with Pool(min(NC, 6)) as p: RS = p.map(chip, CT, chunksize=1)
    L_ = {f"{s}|{v}": np.zeros((len(TFS), nG), bool) for s in ("chip", "own") for v in ("only", "ac", "me3")}; Q = [x[2] for x in RS]; BC = pd.read_csv(f"{HV}/build_counts.tsv", sep="\t").set_index("TF")
    for t, o, _ in RS:
        for v, m in o.items(): L_[f"chip|{v}"][TFS.index(t)] = m
    for i, t in enumerate(TFS):
        q = dict(TF=t, source="own", elements=int(BC.elements[t]), elements_with_signal=int(BC.elements_with_reads[t]))
        for v, f in (("only", "own"), ("ac", "ac"), ("me3", "me3")): z = np.load(f"{HV}/links/{t}.{f}.npz"); m = np.zeros(nG, bool); m[z["gene"]] = True; L_[f"own|{v}"][i] = m & OK[i]; q.update({f"{v}|links": len(z["gene"]), f"{v}|genes": int((m & OK[i]).sum()), f"{v}|elements_dropped": int(BC[f"{f}|elements_dropped"][t]), f"{v}|binding_only_links_dropped": int(BC[f"{f}|own_links_dropped"][t])})
        Q.append(q)
    for s, n in (("chip", "chip_seq"), ("own", "binding_bc")): z = np.load(f"{RC}/{n}_lists.npz", allow_pickle=True); bad = [t for t, a, b in zip(TFS, z["M"], L_[f"{s}|only"]) if (a != b).any()]; print("lists that differ from the saved all-links lists", n, bad); assert not bad
    np.savez_compressed(f"{OUT}/lists.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); Q = pd.DataFrame(Q); Q.to_csv(f"{OUT}/counts.tsv", sep="\t", index=False); print(Q.to_csv(sep="|", index=False)); print("done")
