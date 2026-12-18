# m84 (SPEC.md, "Added: H3K27me3 for the repressors in the published ABC score"), step 1: the P2 lists of the 7 repressors with sqrt(ATAC x H3K27me3) as the activity of every element; all sources. The H3K27ac lists are built again as a check.
import textwrap
src_i = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_p2_imputed.py").read(); i_i = src_i.index('\nif __name__ == "__main__":\n') + 1; pre, mn = src_i[:i_i], textwrap.dedent(src_i[i_i:].split("\n", 1)[1]); MARKS_ = ("atac", "ac")
for a, b in (("exec(head.replace(a_, ", "assert head.count('for m in (\"atac\", \"ac\"):') == 1; exec(head.replace('for m in (\"atac\", \"ac\"):', 'for m in MARKS_:').replace(a_, "), ('np.unique(j[k & OK[i][g]])), " + b_)', 'np.unique(j[k & OK[i][g]])), own_promoter_genes=len(np.unique(g[k & sl & OK[i][g]])), " + b_)')): assert pre.count(a) == 1, a; pre = pre.replace(a, b)
exec(pre); REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; F3 = f"{R}/m84_redo/out/histone_variants/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"
if __name__ == "__main__":
    exec(mn[:mn.index("J = [(t, x)")]); QI = np.load(f"{OB}/lists_original_abc_P2_imputed_unmasked.npz", allow_pickle=True); J = [(t, x) for x in ("chip", "std", "own", "impstd", "impq") for t in REP if (x != "chip" or t in CT) and (not x.startswith("imp") or (x, t) in SB)]; print("sources", J)
    with Pool(min(NC, 16)) as p: R0 = p.map(one, J, chunksize=1)
    for t, x, m, _, _ in R0: assert (m == (QI if x.startswith("imp") else P2)[f"{x}P2|P"][TFS.index(t)]).all(), (t, x)
    print("H3K27ac lists equal the saved ones", flush=True)
    MK["me3"] = marks(F3); x3 = rpm("me3", ec, es, ee); A0 = np.sqrt(E2[NA["atac"]].values * x3); top = float(max(1e6, x3.max())); MARKS_ = ("atac", "me3")
    for p_ in (False, True): QM["me3", p_] = (np.array([0., top]), np.array([0., top]))
    print(f"candidate elements without an H3K27me3 read: {int((x3 == 0).sum())} of {len(x3)}; median reads per million {np.median(x3):.4g}", flush=True)
    with Pool(min(NC, 16)) as p: R3 = p.map(one, J, chunksize=1)
    S_ = ("chip", "std", "own", "impstd", "impq"); L = {f"{s}P2|{v}": np.zeros((len(TFS), nG), bool) for s in S_ for v in ("ac", "me3")}; C = []
    for v, RS in (("ac", R0), ("me3", R3)):
        for t, x, m, c, _ in RS: L[f"{x}P2|{v}"][TFS.index(t)] = m; C.append(dict(mark=v, **c))
    np.savez_compressed(f"{OB}/lists_original_abc_P2_repressors_H3K27me3.npz", tfs=np.array(TFS), genes=np.array(UG), repressors=np.array(REP), **L); pd.DataFrame(C).to_csv(f"{OB}/counts_original_abc_P2_repressors_H3K27me3.tsv", sep="\t", index=False); print("done")
