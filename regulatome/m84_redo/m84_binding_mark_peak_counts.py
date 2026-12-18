# m84 (SPEC.md, "Added: the box plot with binding x histone mark"), step 1: for the 100 kb lists (own peaks, peak strength x mark, share 0.02) the peaks used and the peaks that make a link, 19 ChIP TFs and the repressors. usage: raw | imp
import sys; W_ = sys.argv[1]; assert W_ in ("raw", "imp"); B0_ = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; s_ = open(f"{B0_}/m84_link_strength_floor.py").read(); s_ = s_[:s_.index('\nif __name__ == "__main__":') + 1]; a_ = "w[q].astype(np.float32), hard)"; assert s_.count(a_) == 1; exec(s_.replace(a_, "len(np.unique(e[q][hard])), hard)"))
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}; REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; U = sorted(set(CT) | set(REP)); JB = [(t, s) for s in SRC for t in U if s != "chip" or t in CT]
    with Pool(min(NC, 16)) as p: RS = p.map(job, JB, chunksize=1)
    S = np.load(f"{OB}/lists_link_strength_six_{W_}.npz", allow_pickle=True); assert (S["tfs"].astype(str) == np.array(TFS)).all(); rows = []
    for t, s, o in RS:
        for v in MN:
            L = np.zeros(nG, bool); n = k = 0
            if o is not None: act, g, d, k, hard = o[v]; L[g[hard]] = True; n = len(act)
            assert (L == S[f"{s}|{v}|hard 100 kb, share 0.02"][TFS.index(t)]).all(), (t, s, v); rows.append(dict(source=s, TF=t, mark=v, peaks=n, peaks_with_a_link=int(k), genes=int(L.sum())))
    pd.DataFrame(rows).to_csv(f"{OB}/binding_mark_100kb_peaks_with_a_link_{W_}.tsv", sep="\t", index=False); print("all lists equal the saved ones", len(rows)); print("done")
