# m85 (SPEC.md) steps 1 and 4: the own-binding ABC rule with another activity. chip = ChIP-seq as activity; thin = our own reads thinned.
import sys, os, re, subprocess
R = "/work/users/d/y/dyy12/XuLab/regulatome"; _s = open(f"{R}/m81_tf_abc/m81_build.py").read(); exec(_s[:_s.index('if __name__ == "__main__":')])  # pairs, contact, ends, cnt, hic_rows, UG, TSS, Pool
MODE = sys.argv[1]; assert MODE in ("chip", "thin"); O = f"{R}/m85_weak_signal/out"; os.makedirs(O, exist_ok=True); DA = "/work/users/d/y/dyy12/XuLab/data"; BA = f"{DA}/benchmark_alternatives"
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS = list(M8["tfs"].astype(str)); OK = M8["OK"]; T2 = OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2); assert (M8["genes"].astype(str) == np.array(UG).astype(str)).all()
OWN, CUR = [(np.load(f"{R}/m84_redo/out/{k}_top1000/features.npz", allow_pickle=True)["FA"][:, :, 0] > 0) & OK for k in ("own", "current")]
TOPN, SEED = 1000, 20261214
# ---- elements and gene lists, the m81 / m84 rule
def elements(c, p):  # summits -> merged elements (summit +/- 250) plus promoters, as m81 one()
    pc = np.r_[PC, np.asarray(c).astype(str)]; ps = np.r_[PS, np.asarray(p, np.int64) - 250]; mc, ms, me = [], [], []
    for ch in CHS:
        x = np.sort(np.maximum(ps[pc == ch], 0)); new = np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]] if len(x) else np.array([], bool); i = np.flatnonzero(new); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    mc, ms, me = map(np.concatenate, (mc, ms, me)); g, e, d, h = pairs(mc, (ms + me) / 2); C = contact(g, d, h); slf = (ms[e] - 250 < TS[g]) & (me[e] + 250 > TS[g]); pe = np.zeros(len(mc), bool)
    for ch in CHS: m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right")
    return dict(c=mc, s=ms, e=me, g=g, el=e, C=C, keep=slf | ~pe[e])
def gene_list(E, act, ok_el, i):  # share >= 0.02 over all elements, summed share per gene, top 1,000, ties by largest element activity then at random
    N = act[E["el"]] * E["C"]; S = np.bincount(E["g"], N, nG); sh = N / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = E["keep"] & (sh >= .02) & ok_el[E["el"]]; a = np.bincount(E["g"][k], sh[k], nG); mx = np.zeros(nG); np.maximum.at(mx, E["g"][k], act[E["el"][k]])
    gg = np.flatnonzero((a > 0) & OK[i]); rng = np.random.default_rng(SEED + i); M = np.zeros(nG, bool); M[gg[np.lexsort((rng.random(len(gg)), -mx[gg], -np.round(a[gg], 6)))][:TOPN]] = True; return M
def own_elements(t):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; return elements(P.c.values, (P.s + P.off).values)
# ---- evaluation
def evaluate(L, lab):  # L: {TF: bool genes}; per TF numbers, overlap with own and current, random genes
    rows = []
    for t, M in L.items():
        i = TFS.index(t); M = M & OK[i]; n = int(M.sum()); h = int((M & T2[i]).sum()); nt = int(T2[i].sum()); nl = np.flatnonzero(OK[i] & ~M); rng = np.random.default_rng(SEED + i); m = min(n, len(nl))
        s = np.array([100 * T2[i, rng.choice(nl, m, replace=False)].mean() for _ in range(1000)]) if m >= 10 else np.full(1, np.nan); a = 100 * h / n if n else np.nan
        rows.append(dict(version=lab, TF=t, genes=n, targets=nt, base=100 * nt / OK[i].sum(), in_both=h, precision=a, recall=100 * h / nt if nt else np.nan, linked_changed=a, random_changed=np.median(s), random_lo=np.percentile(s, 2.5), random_hi=np.percentile(s, 97.5), p=(1 + (s >= a).sum()) / (len(s) + 1) if m >= 10 else np.nan,
                         shared_with_own=int((M & OWN[i]).sum()), own_genes=int(OWN[i].sum()), shared_with_current=int((M & CUR[i]).sum()), current_genes=int(CUR[i].sum())))
    return pd.DataFrame(rows)
def swap(L, lab, NP=10000):
    ts = [t for t in L if L[t].any()]; ix = [TFS.index(t) for t in ts]; H = np.array([[(L[a] & OK[j] & T2[j]).sum() for j in ix] for a in ts], float); real = np.trace(H); rng = np.random.default_rng(SEED); nul = np.array([H[np.arange(len(ts)), rng.permutation(len(ts))].sum() for _ in range(NP)])
    return dict(version=lab, TFs=len(ts), hits=real, swapped_mean=nul.mean(), ratio=real / nul.mean(), p=(1 + (nul >= real).sum()) / (NP + 1))
# ---- set-up as m81 main
def setup():
    global HIC, BAD, PC, PS
    with Pool(min(NC, 6)) as p:
        HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32)
        for g, D in p.imap(hic_rows, CHS): HIC[g] = D
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01)
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250; print("set-up done", flush=True)
# ---- inputs
def bam_ends(fs):  # read 5' ends, MAPQ >= 10, no duplicate / secondary / supplementary / unmapped / QC fail; read 2 of a pair skipped
    P = {ch: [] for ch in CHS}; n = 0
    for f in fs:
        pr = subprocess.Popen(["samtools", "view", "-F", "3972", "-q", "10", f] + list(CHS), stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
        for l in pr.stdout:
            a = l.split("\t", 6); fl = int(a[1])
            if a[2] not in P: continue
            if fl & 16:
                ln = sum(int(x) for x, op in re.findall(r"(\d+)([MDN=X])", a[5])); P[a[2]].append(int(a[3]) - 1 + ln - 1)
            else: P[a[2]].append(int(a[3]) - 1)
            n += 1
        pr.wait()
    return {ch: np.sort(np.array(v, np.int64)) for ch, v in P.items()}, n
def peaks(f, kind):  # -> chrom, summit, signal
    if kind == "narrow": D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 6, 9]); return D[0].astype(str).values, np.where(D[9] >= 0, D[1] + D[9], (D[1] + D[2]) // 2).values, D[6].values.astype(float)
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 4]); return D[0].astype(str).values, ((D[1] + D[2]) // 2).values, D[4].values.astype(float)  # ChIP-exo / MACS bed: column 5 = score
def peak_activity(E, S):  # S: list of (chrom, summit, signal); activity = mean over samples of the largest median-scaled signal of the sample's summits in the element
    act = np.zeros(len(E["c"]))
    for c, p, v in S:
        v = v / np.median(v); a = np.zeros(len(E["c"]))
        for ch in CHS:
            m = np.flatnonzero(E["c"] == ch); q = c == ch
            if not len(m) or not q.any(): continue
            j = np.searchsorted(E["e"][m], p[q], "right"); ok = (j < len(m)); j2 = np.where(ok, j, 0); ok &= E["s"][m][j2] <= p[q]; np.maximum.at(a, m[j2[ok]], v[q][ok])
        act += a / len(S)
    return act
CA, EN, GE = f"{BA}/chipatlas", f"{BA}/encode", f"{BA}/geo"; CR = f"{DA}/chip_reps"
GA_ = {"CTCF": ([f"{CR}/ENCFF474ZKB.bam"], f"{EN}/CTCF/ENCFF288APT.bed.gz", "narrow", "HEK293"), "MAZ": ([f"{CR}/ENCFF298ZTU.bam"], f"{EN}/MAZ/ENCFF373VEK.bed.gz", "narrow", "HEK293"), "ZBTB7A": ([f"{CR}/ENCFF421CTJ.bam"], f"{EN}/ZBTB7A/ENCFF928KRQ.bed.gz", "narrow", "HEK293"),
       "ZIC2": ([f"{CR}/ENCFF042EMQ.bam"], f"{EN}/ZIC2/ENCFF187CEY.bed.gz", "narrow", "HEK293"), "ZNF777": ([f"{CR}/ENCFF859NFR.bam"], f"{EN}/ZNF777/ENCFF804ZLF.bed.gz", "narrow", "HEK293"),
       "ZNF282": ([f"{CR}/ZNF282_SRR5197098.markdup.bam", f"{CR}/ZNF282_SRR5197099.markdup.bam"], f"{GE}/ZNF282/GSM2466516_ZNF282-rep2_peaks_processed_score_signal_exo.bed.gz", "bed", "HEK293T")}
GB_ = {"EZH2": ([f"{CA}/EZH2/SRX339949.05.bed", f"{CA}/EZH2/SRX4599909.05.bed"], "HEK293"), "FOXK1": ([f"{CA}/FOXK1/SRX367492.05.bed"], "HEK293"), "HP1": ([f"{CA}/HP1/SRX170376.05.bed", f"{CA}/HP1/SRX170377.05.bed"], "HEK293"),
       "MBD3": ([f"{CA}/MBD3/SRX19843161.05.bed", f"{CA}/MBD3/SRX3114572.05.bed"], "HEK293 + HEK293T"), "MLX": ([f"{CA}/MLX/SRX20729530.05.bed", f"{CA}/MLX/SRX20729531.05.bed"], "HEK293"), "PCGF6": ([f"{CA}/PCGF6/SRX113585.05.bed"], "HEK293"),
       "RBPJ": ([f"{CA}/RBPJ/SRX15903465.05.bed"], "HEK293"), "RELA": ([f"{CA}/RELA/SRX2255898.05.bed", f"{CA}/RELA/SRX4894935.05.bed"], "HEK293"), "SETDB1": ([f"{EN}/SETDB1/ENCFF812YDP.bed.gz"], "HEK293"), "WIZ": ([f"{CA}/WIZ/SRX738356.05.bed"], "HEK293"),
       "ZNF143": ([f"{CA}/ZNF143/SRX159130.05.bed"], "HEK293T"), "ZNF644": ([f"{CA}/ZNF644/SRX738355.05.bed"], "HEK293"), "ZNF768": ([f"{EN}/ZNF768/ENCFF713BAD.bed.gz"], "HEK293"), "ZNF79": ([f"{GE}/ZNF79/GSM2466669_ZNF79_peaks_processed_score_signal_exo.bed.gz"], "HEK293T")}
def chip_a(t):
    b, pf, kind, cl = GA_[t]; X, n = bam_ends(b); i = TFS.index(t); c, p, v = peaks(pf, kind); E1 = elements(c, p); r1 = cnt(X, E1["c"], E1["s"], E1["e"]); E2 = own_elements(t); r2 = cnt(X, E2["c"], E2["s"], E2["e"]); pa = peak_activity(E1, [(c, p, v)])
    print(t, "ChIP reads", n, "peaks", len(c), flush=True)
    return t, {"a1 ChIP reads, ChIP elements": gene_list(E1, r1 / n * 1e6, r1 >= 5, i), "a2 ChIP reads, our elements": gene_list(E2, r2 / n * 1e6, r2 >= 5, i), "a3 ChIP peak strength": gene_list(E1, pa, pa > 0, i)}, dict(TF=t, group="a, reads", cell=cl, chip_reads=n, peaks=len(c), files=" + ".join(os.path.basename(x) for x in b + [pf]))
def chip_b(t):
    fs, cl = GB_[t]; S = [peaks(f, "bed" if "exo" in f else "narrow") for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = elements(c, p); pa = peak_activity(E, S); print(t, "peaks", len(c), flush=True)
    return t, {"b ChIP peak strength": gene_list(E, pa, pa > 0, TFS.index(t))}, dict(TF=t, group="b, peaks only", cell=cl, chip_reads=np.nan, peaks=len(c), files=" + ".join(os.path.basename(x) for x in fs), activity="signal value" if "exo" not in fs[0] else "score")
def thin(a):
    t, f, k = a; i = TFS.index(t); X, n = ends(f"{FR}/TF.{t}.bed.gz"); E = own_elements(t); rng = np.random.default_rng(k)
    if f < 1: X = {ch: v[rng.random(len(v)) < f] for ch, v in X.items()}; n = sum(len(v) for v in X.values())
    r = cnt(X, E["c"], E["s"], E["e"]); return t, f, k, n, gene_list(E, r / n * 1e6, r >= 5, i)
if __name__ == "__main__":
    setup(); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    if MODE == "chip":
        with Pool(min(NC, 6)) as p: RA = p.map(chip_a, list(GA_), chunksize=1)
        with Pool(min(NC, 7)) as p: RB = p.map(chip_b, [t for t in GB_ if t in TFS], chunksize=1)
        L = {}; INFO = pd.DataFrame([r[2] for r in RA + RB])
        for t, d, _ in RA + RB:
            for v, M in d.items(): L.setdefault(v, {})[t] = M
        ga, gb = list(GA_), [t for t in GB_ if t in TFS]; T = []; SW = []
        for v, d in L.items(): T.append(evaluate(d, v)); SW.append(swap(d, v))
        for nm, gr in (("group a", ga), ("group b", gb), ("a + b", ga + gb)):
            T.append(evaluate({t: OWN[TFS.index(t)] for t in gr}, f"own binding top 1,000, {nm}")); T.append(evaluate({t: CUR[TFS.index(t)] for t in gr}, f"current ABC top 1,000, {nm}")); SW.append(swap({t: OWN[TFS.index(t)] for t in gr}, f"own binding top 1,000, {nm}")); SW.append(swap({t: CUR[TFS.index(t)] for t in gr}, f"current ABC top 1,000, {nm}"))
        SW.append(swap({**L["a3 ChIP peak strength"], **L["b ChIP peak strength"]}, "ChIP peak strength, a + b")); T = pd.concat(T, ignore_index=True); SW = pd.DataFrame(SW); T["gap"] = T.linked_changed - T.random_changed
        P = T.groupby("version").apply(lambda q: pd.Series(dict(TFs=len(q), genes=q.genes.sum(), in_both=q.in_both.sum(), targets=q.targets.sum(), precision=100 * q.in_both.sum() / max(q.genes.sum(), 1), recall=100 * q.in_both.sum() / q.targets.sum(), median_precision=q.precision.median(), median_gap=q.gap.median(), higher=int((q.gap > 0).sum()), lower=int((q.gap < 0).sum()), p_below_005=int((q.p < .05).sum())))).reset_index()
        with pd.ExcelWriter(f"{O}/chip_abc.xlsx") as w: P.to_excel(w, sheet_name="pooled", index=False); SW.to_excel(w, sheet_name="swap", index=False); T.to_excel(w, sheet_name="per_TF", index=False); INFO.to_excel(w, sheet_name="inputs", index=False)
        np.savez_compressed(f"{O}/chip_abc_lists.npz", genes=np.array(UG), **{f"{v}|{t}": M for v, d in L.items() for t, M in d.items()})
        print("@@INPUTS"); print(INFO.to_string(index=False)); print("@@POOLED"); print(P.round(3).to_string(index=False)); print("@@SWAP"); print(SW.round(4).to_string(index=False)); print("@@PER_TF"); print(T.round(2).to_csv(sep="\t", index=False))
    else:
        R10 = sorted([t for t in TFS if OWN[TFS.index(t)].any()], key=lambda t: -M8["reads"][TFS.index(t)])[:10]; print("deepest 10", R10, flush=True)
        jobs = [(t, 1.0, 0) for t in R10] + [(t, f, k) for t in R10 for f in (.5, .25) for k in (1, 2, 3)]
        with Pool(min(NC, 10)) as p: RS = p.map(thin, jobs, chunksize=1)
        bad = [t for t, f, k, n, M in RS if f == 1 and (M != OWN[TFS.index(t)]).any()]; print("full-depth lists that differ from m84:", bad, flush=True); assert not bad
        rows = []
        for t, f, k, n, M in RS: e = evaluate({t: M}, f"{f:g}").iloc[0].to_dict(); e.update(fraction=f, draw=k, reads=n, kept_from_full=int((M & OWN[TFS.index(t)]).sum())); rows.append(e)
        T = pd.DataFrame(rows); T["gap"] = T.linked_changed - T.random_changed; P = T.groupby("fraction").apply(lambda q: pd.Series(dict(lists=len(q), precision=100 * q.in_both.sum() / q.genes.sum(), median_precision=q.precision.median(), median_gap=q.gap.median(), mean_gap=q.gap.mean(), genes_kept_from_full=q.kept_from_full.sum() / q.genes.sum() * 100))).reset_index()
        with pd.ExcelWriter(f"{O}/thinning.xlsx") as w: P.to_excel(w, sheet_name="pooled", index=False); T.to_excel(w, sheet_name="per_TF", index=False)
        print("@@POOLED"); print(P.round(3).to_string(index=False)); print("@@PER_TF"); print(T[["TF", "fraction", "draw", "reads", "genes", "in_both", "precision", "linked_changed", "random_changed", "gap", "kept_from_full"]].round(2).to_csv(sep="\t", index=False))
    print("done")
