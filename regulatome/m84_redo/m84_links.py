# m84 (SPEC.md): link table and features for one link set. Usage: m84_links.py own | current
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; LK = sys.argv[1]; assert LK in ("own", "current"); O = f"{R}/m84_redo/out/{LK}"; os.makedirs(O, exist_ok=True)
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); F6 = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); T77 = M8["tfs"].astype(str); GN = M8["genes"].astype(str); OK8 = M8["OK"]; SET = M8["tf_set"].astype(str); assert (F6["genes"].astype(str) == GN).all(); NT, NGn = OK8.shape; assert NT == 77
P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; ABCN = list(F6["abc_names"].astype(str)); ci = {n: k for k, n in enumerate(ABCN)}; T63 = list(F6["tfs"].astype(str)); i63 = np.array([list(T77).index(t) for t in T63])
FA = np.zeros((NT, NGn, len(ABCN)), np.float32); FA[:, :, 8] = 1e6; FA[:, :, 9] = 1e6; NPK = np.zeros(NT, int); rows = []
s = open(f"{R}/m38_link_rules/m38.py").read(); ns = {}; exec(s[:s.index("T25 = pd.read_csv")], ns); CH, TS, NB, V = ns["TSSc"], ns["TSSp"].astype(np.int64), ns["NB"], ns["V"]; assert (np.array(ns["UG"]).astype(str) == GN).all()
if LK == "own":
    A = np.load(f"{R}/m81_tf_abc/out/tf_abc.npz", allow_pickle=True); pa = list(A["tfs"].astype(str)); bad = 0
    for t in P79:
        z = np.load(f"{R}/m81_tf_abc/out/links/{t}.E-peak.A-own.npz"); k = (z["reads"] >= 5) & (z["share"] >= .02); g, st, en, sh, rd, d, slf = [z[x][k] for x in ("gene", "start", "end", "share", "reads", "distance", "self_promoter")]; m = np.bincount(g, minlength=NGn) > 0; bad += int((m != A["E-peak A-own|LS"][pa.index(t)][1, 1]).sum())
        rows.append(pd.DataFrame(dict(TF=t, chrom=CH[g], start=st, end=en, gene=GN[g], TSS=TS[g], share=sh.round(5), own_reads=rd, distance=d, own_promoter=slf.astype(int))))
        if t not in T77: continue
        i = list(T77).index(t); f = FA[i]; slf = slf.astype(bool); n10 = d <= 10000; NPK[i] = len(np.unique(np.char.add(np.char.add(CH[g].astype(str), ":"), st.astype(str)))) if len(g) else 0; rpm = rd / M8["reads"][i] * 1e6
        f[g, 0] = 1; f[g[slf], 1] = 1; f[g[~slf], 2] = 1; f[g[n10], 3] = 1; np.add.at(f[:, 4], g, 1); np.add.at(f[:, 5], g[n10], 1); np.add.at(f[:, 6], g, sh); np.maximum.at(f[:, 7], g, sh); np.minimum.at(f[:, 8], g[~slf], d[~slf]); np.minimum.at(f[:, 9], g, d); np.maximum.at(f[:, 10], g, rpm); np.add.at(f[:, 11], g, rpm); np.maximum.at(f[:, 13], g, rpm * sh)
    print("gene lists that differ from m81", bad); assert bad == 0
else:
    q = open(f"{R}/m64_stage2_ml/m64_features.py").read(); g0 = {}; t_ = open(f"{R}/m48_stage1_top10k/m48_tables.py").read(); exec("import sys\n" + t_[:t_.index("VERS = {")], g0); g0.update(pd=pd, np=np, R=R); g0["TFS"] = list(T77); g0["NT"] = NT; g0["NGn"] = NGn; a, b = q.index("LX = pd.read_csv"), q.index("FA[~OK] = 0"); exec(q[a:b], g0); FA = g0["FA"]; NPK = g0["NPK"]; Le, Lg, Ls, EL = [ns[x] for x in ("Le", "Lg", "Ls", "EL")]; by = g0["by_el"]
    for t in P79:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if not (os.path.exists(f) and os.path.getsize(f)): continue
        P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]
        if not len(P): continue
        c, p = P.c.values.astype(str), (P.s + P.off).values; e = g0["elem_of"](c, p); L = [by[x] for x in np.unique(e[e >= 0]) if x in by]
        if L: r = np.concatenate(L); g = Lg[r]; rows.append(pd.DataFrame(dict(TF=t, chrom=CH[g], start=EL.start.values[Le[r]], end=EL.end.values[Le[r]], gene=GN[g], TSS=TS[g], share=g0["ABCs"][r].round(5), own_reads=-1, distance=g0["DIST"][r], own_promoter=Ls[r].astype(int), rule="ABC element")))
        for ch in np.unique(c):
            gg = np.flatnonzero(CH == ch); m = p[c == ch]
            if len(gg): x, y = np.nonzero(np.abs(m[:, None] - TS[gg][None]) <= 10000); rows.append(pd.DataFrame(dict(TF=t, chrom=ch, start=m[x] - 250, end=m[x] + 250, gene=GN[gg[y]], TSS=TS[gg[y]], share=np.nan, own_reads=-1, distance=np.abs(m[x] - TS[gg[y]]), own_promoter=0, rule="10 kb")))
FA[~OK8] = 0; FA[~OK8, 8] = 1e6; FA[~OK8, 9] = 1e6; L = FA[:, :, 0] > 0
if LK == "own": assert int(L.sum()) == 373365, int(L.sum())
else:
    assert (L == M8["links"]).all(); both = OK8[i63] & F6["OK"]; df = np.abs(FA[i63] - F6["FA"])[both].max(0); print("largest difference from m64, per column", dict(zip(ABCN, df.round(5)))); assert df.max() < 1e-2
X = pd.concat(rows, ignore_index=True); X = X.sort_values(["TF", "chrom", "start", "gene"], kind="stable"); X.to_csv(f"{O}/links.tsv.gz", sep="\t", index=False)
y = X[["TF", "gene"]].drop_duplicates(); k = set(zip(np.array(T77)[np.nonzero(L)[0]], GN[np.nonzero(L)[1]])); u = set(zip(y.TF, y.gene)); print("TF-gene pairs in features but not in the table", len(k - u)); assert not k - u
f6 = dict(zip(T63, F6["tf_fold"].astype(int))); fold = {t: int(f6[t]) for t in T63}; new = sorted([t for t, s_ in zip(T77, SET) if s_ == "development" and t not in fold], key=lambda t: (NPK[list(T77).index(t)], t)); rng = np.random.default_rng(20261207); print("added development TFs", new)
for b0 in range(0, len(new), 5):
    blk = new[b0:b0 + 5]; lab = rng.permutation(5)[:len(blk)]; fold.update({t: int(l) for t, l in zip(blk, lab)})
TF_ = np.array([fold.get(t, -1) if s_ == "development" else -1 for t, s_ in zip(T77, SET)]); assert (TF_[SET == "development"] >= 0).all(); print("TFs per fold", np.bincount(TF_[TF_ >= 0]))
np.savez_compressed(f"{O}/features.npz", tfs=T77, genes=GN, Z=M8["Z"], OK=OK8, FA=FA, abc_names=np.array(ABCN), tf_set=SET, tf_fold=TF_, chrom_fold=F6["chrom_fold"], npk=NPK)
Q = X[X.TF.isin(T77)]; el = lambda d: len(d[["TF", "chrom", "start", "end"]].drop_duplicates()); print(LK, "| all 79 TFs: TFs with a link", X.TF.nunique(), "element-gene links", len(X), "TF-elements", el(X), "distinct elements", len(X[["chrom", "start", "end"]].drop_duplicates()), "TF-gene pairs", len(y), "| 77 TFs, tested genes: TFs", int(L.any(1).sum()), "TF-gene pairs", int(L.sum()), "median per TF", np.median(L.sum(1)), "genes", int(L.any(0).sum()), "| own-promoter links", int(X.own_promoter.sum()), "within 10 kb", int((X.distance <= 10000).sum()), "| TFs without a link", sorted(set(P79) - set(X.TF)), "| TFs linked to over half of the genes", int((L.sum(1) > NGn / 2).sum()))
print("done")
