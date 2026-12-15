# m86 (SPEC.md): share of each TF's own peaks that carry its own motif, against GC-matched ATAC peaks.
import sys, os, re, gzip, subprocess, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import norm
X = "/work/users/d/y/dyy12/XuLab"; W = f"{X}/regulatome/m86_own_motif"; O = f"{W}/out"; V = "/vast/som/xujie_lab/TAGATG-293T/bigwig"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
DB = f"{X}/motif_analysis/cache/motifdb/merged_human_motifs.meme"; FA = f"{X}/downstream/cache/hg38.fa"; FIMO = "/nas/longleaf/rhel9/apps/meme/5.5.7/bin/fimo"; BL = f"{X}/downstream/cache/hg38-blacklist.v2.bed.gz"
CHS = [f"chr{i}" for i in list(range(1, 23)) + ["X"]]; os.makedirs(f"{O}/work", exist_ok=True)
TFS = sorted(d[3:] for d in os.listdir(f"{V}/macs2") if d.startswith("TF.")); SETS = ["q05", "q01", "top1000", "top500"]
FAMILY = {"NEUROD4": ("jaspar|MA1109.2", "family: NEUROD1"), "THAP6": ("h12|THAP1.H12CORE.0.P.B", "family: THAP1 (weak)"), "STAG2": (None, "partner: CTCF")}
SZ = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FA + ".fai")}
def motifs():
    L = open(DB).read().split("\n"); st = [i for i, l in enumerate(L) if l.startswith("MOTIF")] + [len(L)]; B = {L[a].split()[1]: L[a:b] for a, b in zip(st[:-1], st[1:])}; alt = {L[a].split()[1]: L[a].split()[-1] for a in st[:-1]}; own = {}
    for m in B:
        s, x = m.split("|", 1); n = [alt[m].upper()] if s == "jaspar" else [re.split(r"[._@]", x, maxsplit=1)[0].upper()]
        for k in n:
            if k in TFS: own.setdefault(k, []).append(m)
    pr = lambda m: (0 if m.startswith("h12") and ".H12CORE.0." in m else 1 if m.startswith("jaspar") else 2 if m.startswith("cdbk") else 3); R = {t: (min(v, key=lambda m: (pr(m), v.index(m))), "own") for t, v in own.items()}
    FAMILY["STAG2"] = (R["CTCF"][0], "partner: CTCF")
    for t, v in FAMILY.items():
        if t in TFS and t not in R: assert v[0] in B, v; R[t] = v
    return R, B, L[:st[0]]
def blk(c, p):
    b = pd.read_csv(BL, sep="\t", header=None, usecols=[0, 1, 2]); h = np.zeros(len(c), bool)
    for ch in CHS: q = b[b[0] == ch].sort_values(1); m = np.flatnonzero(c == ch); i = np.searchsorted(q[1].values, p[m], "right") - 1; h[m] = (i >= 0) & (p[m] < np.r_[q[2].values, 0][i])
    return h
def regions():
    D = {}
    def put(n, c, s, e, p, sig, pv, q): k = np.isin(c, CHS); assert (e[k] <= np.array([SZ[x] for x in c[k]])).all(), ("beyond the chromosome end", n); k[k] &= ~blk(c[k], p[k]); D[n] = pd.DataFrame(dict(c=c, s=s, e=e, p=p, sig=sig, pv=pv, q=q))[k].reset_index(drop=True)
    for t in TFS:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if not os.path.exists(f) or not os.path.getsize(f): print("no peaks", t); continue
        P = pd.read_csv(f, sep="\t", header=None); P[0] = P[0].astype(str); put(f"own:{t}", P[0].values, P[1].values, P[2].values, (P[1] + P[9]).values, P[6].values, P[7].values, P[8].values)
    sys.argv = ["x", "chip"]; g = {}; s = open(f"{X}/regulatome/m85_weak_signal/m85_abc.py").read(); exec(s[:s.index('if __name__ == "__main__":\n    setup()')], g)
    for t, v in g["GA_"].items():
        if t == "ZNF282": continue  # GSM2466516 is in hg19 coordinates, left out
        P = pd.read_csv(v[1], sep="\t", header=None); mid = ((P[1] + P[2]) // 2).values; np_ = P.shape[1] >= 10 and (P[9] >= 0).all(); put(f"ChIP:{t}", P[0].astype(str).values, P[1].values, P[2].values, (P[1] + P[9]).values if np_ else mid, P[6 if np_ else 4].astype(float).values, np.zeros(len(P)), np.full(len(P), 99.)); print("ChIP", t, len(P), "summit" if np_ else "centre")
    P = pd.read_csv(f"{X}/data/CTCF_majority2of3.bed", sep="\t", header=None); put("bulk:CTCF", P[0].values, P[1].values, P[2].values, ((P[1] + P[2]) // 2).values, np.zeros(len(P)), np.zeros(len(P)), np.full(len(P), 99.))
    P = pd.read_csv(f"{X}/data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None); put("ATAC", P[0].values, P[1].values, P[2].values, ((P[1] + P[2]) // 2).values, np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))); return D
def genome(D):  # GC of summit +/- 50 and merged windows +/- 130 for FIMO
    idx = {l.split("\t")[0]: [int(x) for x in l.split("\t")[1:5]] for l in open(FA + ".fai")}; fh = open(FA, "rb"); WN = []; nw = 0; NF = NC * 4; out = [open(f"{O}/work/w{i}.fa", "w") for i in range(NF)]
    for d in D.values(): d["gc"] = np.nan
    for ch in CHS:
        n, off, lb, lw = idx[ch]; fh.seek(off); a = np.frombuffer(fh.read(n // lb * lw + n % lb), np.uint8); a = a[a != 10] & 0xDF; assert len(a) == n, (ch, len(a), n); gc = np.r_[0, np.cumsum((a == 71) | (a == 67))]; P = []
        for d in D.values(): m = (d.c == ch).values; p = d.p.values[m]; d.loc[m, "gc"] = (gc[np.minimum(p + 51, n)] - gc[np.maximum(p - 50, 0)]) / 101; P.append(p)
        P = np.unique(np.concatenate(P)); s, e = np.maximum(P - 130, 0), np.minimum(P + 131, n); br = np.r_[True, s[1:] > e[:-1]]; s = s[br]; e = e[np.r_[br[1:], True]]
        for x, y in zip(s, e): out[nw % NF].write(f">w{nw}\n{a[x:y].tobytes().decode()}\n"); WN.append((ch, x)); nw += 1
    [f.close() for f in out]; print("windows", nw); return pd.DataFrame(WN, columns=["c", "s"]), NF
def scan(a):
    m, i = a; r = subprocess.Popen([FIMO, "--text", "--no-qvalue", "--thresh", "1e-4", "--bfile", "--motif--", "--verbosity", "1", f"{O}/work/{m}.meme", f"{O}/work/w{i}.fa"], stdout=subprocess.PIPE, text=True); w, p = [], []
    for l in r.stdout:
        if l.startswith("motif_id") or l.startswith("#"): continue
        f = l.split("\t"); w.append(int(f[2][1:])); p.append((int(f[3]) + int(f[4])) // 2 - 1)
    assert r.wait() == 0; return m, np.array(w, int), np.array(p, int)
def main():
    R, B, HD = motifs(); U = sorted({v[0] for v in R.values()}); print(len(TFS), "TFs;", sum(v[1] == "own" for v in R.values()), "own motif;", {t: v for t, v in R.items() if v[1] != "own"}); print("no known motif:", [t for t in TFS if t not in R])
    for j, m in enumerate(U): open(f"{O}/work/m{j}.meme", "w").write("\n".join(HD + B[m]) + "\n")
    D = regions(); WN, NF = genome(D); H = {j: ([], []) for j in range(len(U))}
    with Pool(NC) as p:
        for m, w, q in p.imap_unordered(scan, [(f"m{j}", i) for j in range(len(U)) for i in range(NF)]): H[int(m[1:])][0].append(w); H[int(m[1:])][1].append(q)
    ci = {c: i for i, c in enumerate(CHS)}; G = 1 << 30; wk = WN.c.map(ci).values.astype(np.int64) * G + WN.s.values; HK = []
    for j in range(len(U)): w, q = np.concatenate(H[j][0]), np.concatenate(H[j][1]); HK.append(np.unique(wk[w] + q))
    print("hits per motif", {U[j]: len(h) for j, h in enumerate(HK)})
    import time; np.savez(f"{O}/work/hits.npz", **{f"m{j}": h for j, h in enumerate(HK)}); T0 = time.time(); print("hits saved", time.ctime(), "regions", {k: len(d) for k, d in D.items() if k == "ATAC"}, flush=True)
    for d in D.values():  # per region and motif: hit within 50; nearest; hits within 20 and 20-100
        k = d.c.map(ci).values.astype(np.int64) * G + d.p.values; n = len(U); d.attrs["i50"] = np.zeros((len(d), n), bool); d.attrs["n20"] = np.zeros((len(d), n), np.int16); d.attrs["n100"] = np.zeros((len(d), n), np.int16); d.attrs["near"] = np.full((len(d), n), 999, np.int32)
        for j, h in enumerate(HK):
            c = lambda r: np.searchsorted(h, k + r, "right") - np.searchsorted(h, k - r, "left"); d.attrs["i50"][:, j] = c(50) > 0; d.attrs["n20"][:, j] = c(20); d.attrs["n100"][:, j] = c(100) - c(20); i = np.searchsorted(h, k); hh = np.r_[-G, h, 1 << 60]; d.attrs["near"][:, j] = np.minimum(np.minimum(k - hh[i], hh[i + 1] - k), 999)
    A = D["ATAC"]; ab = (A.gc.values * 50).astype(int); ROW = []; RT = {}; SH = {}
    dens = lambda d, ix, j: (d.attrs["n20"][ix, j].sum() / 41) / max(d.attrs["n100"][ix, j].sum() / 160, 1e-9)
    for name, d in D.items():
        if name == "ATAC": continue
        print(name, round(time.time() - T0), "s", flush=True)
        o = np.lexsort((-d.pv, -d.sig)); S = {"q05": np.flatnonzero(d.q >= -np.log10(.05)), "q01": np.flatnonzero(d.q >= 2), "top1000": o[:1000], "top500": o[:500]} if name.startswith("own") else {"all": np.arange(len(d)), **({"top1000": o[:1000], "top500": o[:500]} if name.startswith("ChIP") else {})}
        for st, ix in S.items():
            if not len(ix): continue
            q = d.iloc[ix]; ov = np.zeros(len(A), bool)
            for ch in CHS: m = np.flatnonzero(A.c.values == ch); y = q[q.c == ch]; ov[m] = np.searchsorted(np.sort(y.s.values), A.e.values[m], "left") > np.searchsorted(np.sort(y.e.values), A.s.values[m], "right")
            bg = np.flatnonzero(~ov); nb = np.bincount(ab[bg], minlength=51); ok = np.flatnonzero(nb >= 20); fb = (d.gc.values[ix] * 50).astype(int); fb = ok[np.abs(fb[:, None] - ok[None]).argmin(1)]; w = np.bincount(fb, minlength=51); s1 = np.stack([np.bincount(ab[bg], A.attrs["i50"][bg, j], 51) for j in range(len(U))], 1); pb = s1 / np.maximum(nb, 1)[:, None]
            n = len(ix); hit = d.attrs["i50"][ix].sum(0); ex = (w[:, None] * pb).sum(0); vr = (w[:, None] * pb * (1 - pb) * (1 + w / np.maximum(nb, 1))[:, None]).sum(0); RT[name, st] = (hit / n) / np.maximum(ex / n, 1e-9); SH[name, st] = hit / n
            t = name.split(":")[1]
            if t not in R: ROW.append(dict(TF=t, source=name.split(":")[0], set=st, peaks=n, motif="", motif_kind="none known", gc=q.gc.mean())); continue
            j = U.index(R[t][0]); nr = d.attrs["near"][ix, j]; z = (hit[j] - ex[j]) / np.sqrt(max(vr[j], 1e-9))
            ROW.append(dict(TF=t, source=name.split(":")[0], set=st, peaks=n, motif=U[j], motif_kind=R[t][1], gc=q.gc.mean(), with_motif=hit[j], motif_pct=100 * hit[j] / n, background_pct=100 * ex[j] / n, ratio=RT[name, st][j], z=z, p=2 * norm.sf(abs(z)), centre_density=dens(d, ix, j), centre_density_ATAC=dens(A, bg, j), median_distance=np.median(nr[nr <= 100]) if (nr <= 100).any() else np.nan))
    T = pd.DataFrame(ROW)
    for (src, st), g in T[T.p.notna() & ~T.motif_kind.str.startswith("partner")].groupby(["source", "set"]): o = np.argsort(g.p.values); q = np.minimum.accumulate((g.p.values[o] * len(g) / np.arange(1, len(g) + 1))[::-1])[::-1]; T.loc[g.index[o], "q"] = np.minimum(q, 1)
    for i, r in T[(T.source == "own") & T.p.notna()].iterrows():
        j = U.index(r.motif); ot = [u for u in TFS if u != r.TF and (f"own:{u}", r.set) in SH and not (R.get(u, ("",))[0] == r.motif)]; s = np.array([SH[f"own:{u}", r.set][j] for u in ot]) * 100; rt = np.array([RT[f"own:{u}", r.set][j] for u in ot])
        T.loc[i, ["others_median_pct", "others_min_pct", "others_max_pct", "others_median_ratio", "own_ratio_rank"]] = [np.median(s), s.min(), s.max(), np.median(rt), 1 + (rt > r.ratio).sum()]; T.loc[i, "ranked_among"] = len(ot) + 1
    Z = pd.read_excel(f"{X}/regulatome/m85_weak_signal/out/gold_standard_checks.xlsx", sheet_name=None); Z = next(v for v in Z.values() if "frip_pct" in v.columns)[["TF", "own_reads", "frip_pct"]]; C = pd.read_excel(f"{X}/regulatome/m85_weak_signal/out/chip_agreement.xlsx", sheet_name="peaks_elements")
    Q = pd.DataFrame(dict(TF=TFS, peaks_q05=[int((D[f"own:{t}"].q >= -np.log10(.05)).sum()) if f"own:{t}" in D else 0 for t in TFS], peaks_q01=[int((D[f"own:{t}"].q >= 2).sum()) if f"own:{t}" in D else 0 for t in TFS])).merge(Z, "left", "TF").merge(C[C.matched].set_index("own_TF").in_ChIP_peak_pct.rename("in_own_ChIP_pct"), "left", left_on="TF", right_index=True).merge(C[~C.matched].groupby("own_TF").in_ChIP_peak_pct.agg(other_ChIP_min_pct="min", other_ChIP_max_pct="max"), "left", left_on="TF", right_index=True)
    Q["motif"] = [R.get(t, ("",))[0] for t in TFS]; Q["motif_kind"] = [R.get(t, ("", "none known"))[1] for t in TFS]; K = T[(T.source == "own") & T.q.notna()]; N = K.groupby("set").apply(lambda g: pd.Series(dict(TFs=len(g), enriched=int(((g.q < .05) & (g.ratio > 1)).sum()), enriched_1_2=int(((g.q < .05) & (g.ratio >= 1.2)).sum()), depleted=int(((g.q < .05) & (g.ratio < 1)).sum()), median_ratio=g.ratio.median(), ratio_above_1=int((g.ratio > 1).sum()), own_rank_top5=int((g.own_ratio_rank <= 5).sum()), chance_top5=(5 / g.ranked_among).sum(), centred=int((g.centre_density > 1.2).sum())))).reindex(SETS).reset_index()
    with pd.ExcelWriter(f"{O}/own_motif_in_peaks.xlsx") as w: T[T.source == "own"].to_excel(w, sheet_name="own_peaks", index=False); T[T.source != "own"].to_excel(w, sheet_name="ChIP_reference", index=False); N.to_excel(w, sheet_name="counts", index=False); Q.to_excel(w, sheet_name="TF_quality", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500); print("@@COUNTS"); print(N.round(2).to_string(index=False)); print("@@REF"); print(T[T.source != "own"].drop(columns=["q", "gc"]).round(3).dropna(axis=1, how="all").to_string(index=False))
    print("@@TABLE TF|kind|set:n,motif%,bg%,ratio,q,centre,rank"); Y = T[(T.source == "own") & T.p.notna()]
    for t, g in Y.groupby("TF"): print(t, g.motif_kind.iloc[0], *[f"{r.set}:{r.peaks},{r.motif_pct:.1f},{r.background_pct:.1f},{r.ratio:.2f},{r.q:.1e},{r.centre_density:.2f}/{r.centre_density_ATAC:.2f},{r.own_ratio_rank:.0f};{r.others_median_pct:.1f}[{r.others_min_pct:.1f}-{r.others_max_pct:.1f}]" for r in g.itertuples()], sep="|")
    print("@@QUALITY"); print(Q.round(2).to_csv(index=False)); [os.remove(f"{O}/work/w{i}.fa") for i in range(NF)]; print("done")
if __name__ == "__main__": main()
