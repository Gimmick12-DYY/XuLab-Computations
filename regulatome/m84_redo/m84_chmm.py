# m84 (SPEC.md) step 5: ChromHMM class and direction on own-binding links. build | fit <task> | summary. m72 code; links, TFs and z from the link set; random genes are plain random.
from m84_lib import *
what = sys.argv[1]; C = f"{W}/chmm"; os.makedirs(f"{C}/out", exist_ok=True); os.makedirs(f"{P}/chmm", exist_ok=True)
if what == "build":
    a = load("m72_chromhmm_direction/m72_build.py", [('B = f"{R}/m72_chromhmm_direction"; O = f"{B}/out"', f'B = "{C}"; O = f"{{B}}/out"', 1), ('f"{R}/m64_stage2_ml/out/features.npz"', "FEAT", 1), ("; assert int(LINK.sum()) == 183470", "", 1), ('assert list(F64["tfs"].astype(str)) == list(TFS); ', 'TFS = list(F64["tfs"].astype(str)); NT = len(TFS); Z = F64["Z"].astype(float); OK = F64["OK"]; AZ = np.abs(np.nan_to_num(Z)); assert (F64["genes"].astype(str) == np.array(UG).astype(str)).all(); ', 1),
        ("pd.qcut(pd.Series(ex[ok]).rank(method=\"first\"), 10, labels=False).values", "0", 1), ('"all 63"', 'f"all {NT}"', 1), ('"dev 43"', '"dev"', 1), ('"test 20"', '"test"', 1), ("expression-decile-matched unlinked genes", "plain random unlinked genes", 1),
        ("of the summit; else ChromHMM state at the summit", "of the element's middle; else ChromHMM state at its middle", 1), ("class of the strongest linked peak (max signalValue)", "class of the linked element with the most own reads", 1)])
    i, j = a.index("for i, t in enumerate(TFS):\n    P = pd.read_csv"), a.index("assert ((CLS >= 0) == LINK).all()")
    mine = '''
TB5 = pd.read_csv(f"{W}/links.tsv.gz", sep="\\t"); TB5 = TB5[TB5.TF.isin(TFS)]; assert (TB5.own_reads >= 5).all(); gx = pd.Series(range(NGn), index=np.array(UG).astype(str)); TB5["g"] = gx.reindex(TB5.gene).values
def over(S, c, s, e, vals):  # per interval: n overlapped, max and sum of each value column
    n = np.zeros(len(c), int); mx = np.zeros((len(c), len(vals))); su = mx.copy()
    for ch in np.unique(c):
        q = np.flatnonzero(S[0] == ch)
        if not len(q): continue
        q = q[np.argsort(S[1][q], kind="stable")]; st, en = S[1][q], np.maximum.accumulate(S[2][q]); m = np.flatnonzero(c == ch); a, b = np.searchsorted(en, s[m], "right"), np.searchsorted(st, e[m], "left")
        for k, x, y in zip(m, a, b):
            h = q[x:y][S[2][q[x:y]] > s[k]]
            if len(h): n[k] = len(h); mx[k] = [v[h].max() for v in vals]; su[k] = [v[h].sum() for v in vals]
    return n, mx, su
IDR = (AP.c.values.astype(str), AP.s.values, AP.e.values); ABE = (EL.chr.values.astype(str), EL.start.values, EL.end.values)
for i, t in enumerate(TFS):
    D = TB5[TB5.TF == t]; D = D[OK[i, D.g.values]]
    if not len(D): assert not LINK[i].any(), t; print(t, 0, flush=True); continue
    E5 = D[["chrom", "start", "end", "own_reads"]].drop_duplicates(["chrom", "start"]).reset_index(drop=True); c5, s5, e5 = E5.chrom.values.astype(str), E5.start.values, E5.end.values; pc, pc1 = pclass(c5, (s5 + e5) // 2); na, am, _ = over(IDR, c5, s5, e5, [AP.sig.values.astype(float)]); ne, em, es = over(ABE, c5, s5, e5, [EATAC, EK27])
    E5 = E5.assign(k=np.arange(len(E5)), cl=pc, cl1=pc1, atac=na > 0, asg=am[:, 0], nel=ne > 0, at=es[:, 0], k27=es[:, 1]); PKC.append({"TF": t, "linked elements": len(E5), **{f"middle {CL[k]}": int((pc == k).sum()) for k in range(4)}, **{f"+-1 kb {CL[k]}": int((pc1 == k).sum()) for k in range(4)}, "elements in ATAC": int((na > 0).sum())})
    D = D[["chrom", "start", "g", "share", "own_reads"]].merge(E5.drop(columns=["end", "own_reads"]), on=["chrom", "start"]); D["sig"] = D.own_reads; assert set(D.g.unique()) == set(np.flatnonzero(LINK[i])), t
    D = D.sort_values(["g", "sig", "cl"], ascending=[True, False, True]); top = D.drop_duplicates("g"); CLS[i, top.g.values] = top.cl.values; CLS1K[i, top.g.values] = D.sort_values(["g", "sig", "cl1"], ascending=[True, False, True]).drop_duplicates("g").cl1.values
    cnt = D.groupby(["g", "cl"]).size().unstack(fill_value=0).reindex(columns=range(4), fill_value=0); NPC[i, cnt.index.values] = cnt.values; sh = D.groupby(["g", "cl"]).share.sum().unstack(fill_value=0).reindex(columns=range(4), fill_value=0); ASH[i, sh.index.values] = sh.values / sh.values.sum(1, keepdims=True)
    q = D.groupby("g").agg(n=("k", "size"), na=("atac", "sum"), sm=("asg", "max"), amax=("at", "max"), asum=("at", "sum"), ne=("nel", "sum"), amean=("at", "mean"), kmax=("k27", "max"), ksum=("k27", "sum")); x = q.index.values
    FAT[i, x] = np.c_[q.amax, q.asum, q.na, q.na / q.n, q.sm, q["ne"], q.amean]; FK[i, x] = np.c_[q.kmax, q.ksum]; print(t, len(E5), int(LINK[i].sum()), np.bincount(CLS[i][LINK[i]], minlength=4), flush=True)
'''
    run(a[:i] + mine.lstrip() + a[j:], "m72_build.py")
elif what == "fit": sys.argv = ["x", sys.argv[2]]; run(load("m72_chromhmm_direction/m72_fit.py", [('B = f"{R}/m72_chromhmm_direction"', f'B = "{C}"', 1), ('f"{M64}/out/features.npz"', "FEAT", 1)]), "m72_fit.py")
else: run(load("m72_chromhmm_direction/m72_summary.py", [('B = f"{R}/m72_chromhmm_direction"; O = f"{B}/out"; PL = f"{B}/plots"', f'B = "{C}"; O = f"{{B}}/out"; PL = "{P}/chmm"', 1), ('f"{R}/m64_stage2_ml/out/features.npz"', "FEAT", 1), ('"dev 43 (cross-validated)"', '"dev (cross-validated)"', 1), ('"test 20 (scored once)"', '"test (held out)"', 1), ('== "all 63"', '== f"all {NT}"', 1), ("Random genes, expression-matched", "Random genes", 1), ('axs[0].legend(frameon=False, fontsize=9 if sl else 4.2, loc="upper right")', 'axs[0].legend(frameon=False, fontsize=11 if sl else 5, loc="upper left", bbox_to_anchor=(-.05, -.24), ncol=3)', 1), ("trained on all 43 dev TFs, fitted once with frozen settings", "trained on all dev TFs with frozen settings; these test TFs were scored before with other links", 1)]), "m72_summary.py")
