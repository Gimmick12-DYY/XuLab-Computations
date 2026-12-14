# m81 (SPEC.md): contact for every element-gene pair, the check against m2c / Stage 1, and the TF-ABC gene scores for 79 TFs x 6 versions.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])  # UG, EL, Le, Lg, rule_abc, window, V, NB
sys.path.insert(0, f"{R}/m2_abc/abc_v1.1.2/workflow/scripts"); np.Inf = np.inf; import hic as H_
B = f"{R}/m81_tf_abc"; OUT = f"{B}/out"; os.makedirs(f"{OUT}/links", exist_ok=True); FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; HD = f"{R}/m2c_abc_canonical/inputs/hic5kb_fixed"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; nG = len(UG); CH = TSSc; TS = TSSp.astype(np.int64); CHS = sorted(set(CH)); WIN = 5000000; RES = 5000; HW = 1001; GAM, SCA, GREF = 1.024238616787792, 5.9594510043736655, .87; SREF = -4.80 + 11.63 * GREF; plw = H_.get_powerlaw_at_distance
EL = pd.read_csv(f"{NB}/Neighborhoods/EnhancerList.txt", sep="\t", usecols=["chr", "start", "end", "class", "H3K27ac.RPM", "normalized_h3K27ac", "activity_base"]); GA = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "tss"])
def hic_rows(ch):
    g = np.flatnonzero(CH == ch); D = np.full((len(g), 2 * HW + 1), np.nan, np.float32)
    if not os.path.exists(f"{HD}/{ch}/{ch}.KRobserved.gz"): return g, D
    h = H_.load_hic_juicebox(f"{HD}/{ch}/{ch}.KRobserved.gz", f"{HD}/{ch}/{ch}.KRnorm.gz", False, RES, 100, WIN, 0, GAM, SCA); b1, b2, v = h.bin1.values.astype(np.int64), h.bin2.values.astype(np.int64), h.hic_contact.values; m = np.abs(b1 - b2) <= HW; b1, b2, v = b1[m], b2[m], v[m]
    o = np.lexsort((b2, b1)); a1, a2, av = b1[o], b2[o], v[o]; o = np.lexsort((b1, b2)); c1, c2, cv = b1[o], b2[o], v[o]
    for k, i in enumerate(g):
        t = TS[i] // RES; x, y = np.searchsorted(a1, [t, t + 1]); D[k, a2[x:y] - t + HW] = av[x:y]; x, y = np.searchsorted(c2, [t, t + 1]); D[k, c1[x:y] - t + HW] = cv[x:y]
    return g, D
def pairs(c, mid):  # every element-gene pair with |midpoint - TSS| < 5 Mb: gene, element, distance, Hi-C
    G_, E_ = [], []
    for ch in CHS:
        e = np.flatnonzero(c == ch)
        if not len(e): continue
        e = e[np.argsort(mid[e], kind="stable")]; x = mid[e]; g = np.flatnonzero(CH == ch); a = np.searchsorted(x, TS[g] - WIN, "right"); b = np.searchsorted(x, TS[g] + WIN, "left"); n = b - a; G_.append(np.repeat(g, n)); E_.append(e[np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())])
    g, e = np.concatenate(G_).astype(np.int32), np.concatenate(E_).astype(np.int32); d = np.abs(mid[e] - TS[g]); rel = np.floor(mid[e] / RES).astype(np.int64) - TS[g] // RES; return g, e, d, HIC[g, rel + HW]
def contact(g, d, h):
    p = plw(d, GAM, SCA); h = np.where(BAD[g], plw(d, GAM, SCA, min_distance=RES), np.nan_to_num(h)); return (h * plw(d, GREF, SREF) / p + np.minimum(p, plw(RES, GAM, SCA, RES))).astype(np.float32)
def ends(f):
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); p = np.where(D.st.values == "+", D.s.values, D.e.values - 1); c = D.c.astype(str).values; return {ch: np.sort(p[c == ch]) for ch in CHS}, len(D)
def cnt(X, c, s, e):
    n = np.zeros(len(c), np.int64)
    for ch in CHS: m = np.flatnonzero(c == ch); n[m] = np.searchsorted(X[ch], e[m], "left") - np.searchsorted(X[ch], s[m], "left")
    return n
def k27(c, s, e):  # H3K27ac reads overlapping, per million
    n = np.zeros(len(c), float)
    for ch in CHS: m = np.flatnonzero(c == ch); n[m] = np.searchsorted(KS[ch], e[m], "left") - np.searchsorted(KE[ch], s[m], "right")
    return n / KN * 1e6
def score(g, e, d, C, slf, kp, act, rd, st, en, t, ver):
    N = act[e] * C; S = np.bincount(g, N, nG); sh = N / np.where(S[g] > 0, S[g], 1); mx = np.zeros(nG); np.maximum.at(mx, g, sh); r = rd[e]; LS = np.zeros((3, 3, nG), bool); nl = np.zeros((3, 3), int)
    for a, th in enumerate((.01, .02, .05)):
        for b, fl in enumerate((2, 5, 10)): k = kp & (sh >= th) & (r >= fl); LS[a, b, g[k]] = True; nl[a, b] = k.sum()
    k = kp & (sh >= .02) & (r >= 2); np.savez_compressed(f"{OUT}/links/{t}.{ver}.npz", gene=g[k], start=st[e[k]], end=en[e[k]], share=sh[k].astype(np.float32), reads=r[k], distance=d[k].astype(np.int32), self_promoter=slf[k]); q = k & (r >= 5)
    return dict(S=S, Smax=mx, Sprom=np.bincount(g, N * slf, nG), n02=np.bincount(g, sh >= .02, nG), LS=LS, nl=nl, dist=np.histogram(d[q], [0, 1e3, 1e4, 5e4, 2e5, 1e6, 5e6])[0])
def one(t):
    X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = {}; f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; pc, ps = PC, PS
    if os.path.exists(f) and os.path.getsize(f):
        P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; pc = np.r_[PC, P.c.values.astype(str)]; ps = np.r_[PS, (P.s + P.off).values - 250]
    mc, ms, me = [], [], []
    for ch in CHS:
        x = np.sort(np.maximum(ps[pc == ch], 0)); new = np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]] if len(x) else np.array([], bool); i = np.flatnonzero(new); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    mc, ms, me = map(np.concatenate, (mc, ms, me)); g, e, d, h = pairs(mc, (ms + me) / 2); C = contact(g, d, h); slf = (ms[e] - 250 < TS[g]) & (me[e] + 250 > TS[g])  # merged element overlapping TSS +/- 250
    pe = np.zeros(len(mc), bool)
    for ch in CHS: m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right")
    kpe = slf | ~pe[e]
    for ver, (c, st, en, K, Q) in {"E-atac": ELS["E-atac"], "E-bin": ELS["E-bin"], "E-peak": (mc, ms, me, k27(mc, ms, me), (g, e, d, C, slf, kpe))}.items():
        rd = cnt(X, c, st, en); a = rd / n * 1e6
        for an, act in (("A-own", a), ("A-ownK27", np.sqrt(a * K))): r[f"{ver} {an}"] = score(*Q, act, rd, st, en, t, f"{ver}.{an}")
    lk = np.zeros(nG, bool); print(t, n, "reads", len(mc), "peak elements", flush=True); return r, n, len(mc)
if __name__ == "__main__":
    with Pool(min(NC, 6)) as p: HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32); [HIC.__setitem__(g, D) for g, D in p.imap(hic_rows, CHS)]
    # E-atac pairs, genes without promoter Hi-C, check against m2c
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01); C = contact(g, d, h); print("pairs", len(g), "genes set to the power law", int(BAD.sum()), flush=True)
    N = EL.activity_base.values[e] * C; S = np.bincount(g, N, nG); sh = np.where(slf, 1., N / S[g]); LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score"]); LX = LX[LX.TargetGene.isin(gi)]; key = Lg.astype(np.int64) * len(EL) + Le; mine = g.astype(np.int64) * len(EL) + e; o = np.argsort(mine); j = np.searchsorted(mine[o], key); assert (mine[o][j] == key).all(); diff = np.abs(sh[o][j] - LX["ABC.Score"].values); keepA = slf | (EL["class"].values[e] != "promoter"); same = np.isin(mine[keepA & (sh >= .02)], key); print(f"check m2c: links in file {len(np.unique(key))}, mine {int((keepA & (sh >= .02)).sum())}, mine not in file {int((~same).sum())}; score difference max {np.nanmax(diff):.2e}, median {np.median(diff):.1e}", flush=True); mk = keepA & (sh >= .02)
    Le0, Lg0, Ls0 = Le, Lg, Ls; Q77 = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool); bad = 0
    for i, t in enumerate(P79):
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if not (os.path.exists(f) and os.path.getsize(f)): continue
        P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]
        if not len(P): continue
        c5, p5 = P.c.values.astype(str), (P.s + P.off).values; b = np.zeros(len(EL), bool); x = elem_of(c5, p5); b[x[x >= 0]] = True; l = np.zeros(nG, bool); l[g[mk & b[e]]] = True; bad += int(((l | window(c5, p5, 10000)) != Q77[i]).sum())
    print("check Stage 1: gene links that differ over 79 TFs:", bad, "of", int(Q77.sum()), flush=True); assert (~same).sum() == 0 and bad == 0 and np.nanmax(diff) < .001
    KK = pd.read_csv(f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"], dtype={"c": "category"}); KN = len(KK); kc = KK.c.astype(str).values; KS = {ch: np.sort(KK.s.values[kc == ch]) for ch in CHS}; KE = {ch: np.sort(KK.e.values[kc == ch]) for ch in CHS}; del KK, kc
    m = np.isin(c, CHS); v = k27(c, st, en)[m]; w = EL["H3K27ac.RPM"].values[m]; print(f"check H3K27ac reads per million: correlation {np.corrcoef(v, w)[0, 1]:.5f}, median ratio {np.median(v[w > .5] / w[w > .5]):.3f}", flush=True)
    ELS = {"E-atac": (c, st, en, EL.normalized_h3K27ac.values.astype(float), (g, e, d, C, slf, keepA))}
    bc, bs = [], []
    for ch in CHS: n = int(max(GA.tss[GA.chr == ch].max() + WIN, en[c == ch].max()) // RES) + 1; bc.append(np.repeat(ch, n)); bs.append(np.arange(n) * RES)
    bc, bs = np.concatenate(bc), np.concatenate(bs); G2 = pairs(bc, bs + RES / 2); ELS["E-bin"] = (bc, bs, bs + RES, k27(bc, bs, bs + RES), (G2[0], G2[1], G2[2], contact(G2[0], G2[2], G2[3]), bs[G2[1]] == TS[G2[0]] // RES * RES, np.ones(len(G2[0]), bool))); print("bin pairs", len(G2[0]), flush=True); del G2
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250
    with Pool(NC) as p: RS = p.map(one, P79, chunksize=1)
    OUTD = {"tfs": np.array(P79), "genes": UG, "reads": np.array([r[1] for r in RS]), "peak_elements": np.array([r[2] for r in RS])}
    for ver in RS[0][0]:
        for q in RS[0][0][ver]: OUTD[f"{ver}|{q}"] = np.stack([r[0][ver][q] for r in RS])
    np.savez_compressed(f"{OUT}/tf_abc.npz", **OUTD); print("done")
