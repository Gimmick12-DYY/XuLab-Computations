# m88 rerun: link table (peak, gene) under the main rule of 2026-12-20 (m84_contact_rules.py, contact at least 1.5 times typical). usage: raw | imp
import sys, textwrap; MD = sys.argv[1]; BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; s_ = open(f"{BD}/m84_contact_rules.py").read(); i0 = s_.index('if CR_AV[1] == "build":\n') + len('if CR_AV[1] == "build":\n'); i1 = s_.index("    def one(a_):")
sys.argv = ["x", "build", MD]; exec(s_[:s_.index('if CR_AV[1] == "build":')]); exec(textwrap.dedent(s_[i0:i1]))
M88 = "/work/users/d/y/dyy12/XuLab/regulatome/m88_example_search/out"
def one(a_):
    t, src = a_; i = TFS.index(t); E, a = sites(t, src)
    if E is None or a is None: return t, src, None
    k = np.flatnonzero(np.abs(E["d"]) <= 1e5); g, e, d = E["g"][k], E["el"][k], np.abs(E["d"][k]); act = np.sqrt(a * rpm("me3" if t in CR_RP else "ac", E["c"], E["s"], E["e"]))[e]; ok = E["keep"][k] & OK[i][g]; b = np.floor((E["s"] + E["e"]) / 2 / RES).astype(np.int64)[e] - TS[g] // RES; nb = np.abs(b) <= 1
    h = np.nan_to_num(HIC[g, b + HW]); oe = h / EXP[np.abs(b)]; w = act * h * plw(d, GREF, SREF) / plw(d, GAM, SCA); S = np.bincount(g, w, nG); f = ok & (w > 0) & (w >= .02 * S[g]) & (nb | (oe >= 1.5)); mx = np.zeros(len(a)); np.maximum.at(mx, e[f], w[f]); G_ = np.array(UG).astype(str)
    return t, src, pd.DataFrame(dict(TF=t, source=src, chrom=np.asarray(E["c"]).astype(str)[e[f]], start=E["s"][e[f]], end=E["e"][e[f]], gene=G_[g[f]], TSS=TS[g[f]], distance=d[f], share=(w[f] / S[g[f]]).round(4), contact_over_typical=oe[f].round(2), best_gene=w[f] >= mx[e[f]]))
setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(23)], float); SS = ("chip", "own") if MD == "raw" else ("impq",)
with Pool(min(NC, 20)) as p: RS = p.map(one, [(t, s) for s in SS for t in (CT if s == "chip" else TFS)], chunksize=1)
for s in SS:
    L = pd.concat([r[2] for r in RS if r[1] == s and r[2] is not None], ignore_index=True); ref = np.load(CR_F.format("lists", CR_C, CR_SRC[s], "npz"), allow_pickle=True)["lists"]; m = np.zeros_like(ref); m[[TFS.index(t) for t in L.TF], [list(np.array(UG).astype(str)).index(g) for g in L.gene]] = True; assert (m == ref).all(), s
    print(s, "links", len(L), "TF-gene pairs", int(m.sum()), "equal the saved lists", flush=True); L.to_csv(f"{M88}/links_c15_{s}.tsv.gz", sep="\t", index=False)
print("done")
