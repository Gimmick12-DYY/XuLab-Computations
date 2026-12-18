# m84 (SPEC.md, O1): TF peaks on and off the candidate elements of the published ABC run; also saves the ChIP-seq read starts for m84_original_abc_build.py.
import os, sys, subprocess; os.environ["PATH"] = "/work/users/d/y/dyy12/conda/envs/atac/bin:" + os.environ["PATH"]
src_sb = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(src_sb[:src_sb.index("def lists(")]); OB = f"{R}/m84_redo/out/binding_histone"; CS = f"{OB}/chip_read_starts"; os.makedirs(CS, exist_ok=True)
RD = {t: x[0] for t, x in GA_.items()}; RD["SETDB1"] = [f"{DA}/SETDB1_HEK293.bam"]
AWK = r'''BEGIN{OFS="\t"} {p=$4-1; if (int($2/16)%2) {c=$6; l=0; while (match(c,/^[0-9]+[A-Z=]/)) {n=substr(c,1,RLENGTH-1)+0; o=substr(c,RLENGTH,1); if (o ~ /[MDNX=]/) l+=n; c=substr(c,RLENGTH+1)} p+=l-1} print $3,p}'''
def bam(a_):  # read starts with the filters of bam_ends
    t, f, reg = a_; p = subprocess.Popen(["samtools", "view", "-F", "3972", "-q", "10", f, *reg], stdout=subprocess.PIPE); q = subprocess.Popen(["awk", AWK], stdin=p.stdout, stdout=subprocess.PIPE); D = pd.read_csv(q.stdout, sep="\t", header=None, names=["c", "p"], dtype={"c": str, "p": np.int64}); assert q.wait() == 0 and p.wait() == 0; return t, {ch: x.p.values for ch, x in D.groupby("c")}
def merged(c, s, e):
    o = {}
    for ch in CHS:
        q = np.flatnonzero(c == ch)
        if not len(q): continue
        q = q[np.argsort(s[q], kind="stable")]; a, b = s[q], np.maximum.accumulate(e[q]); new = np.r_[True, a[1:] >= b[:-1]]; i = np.flatnonzero(new); o[ch] = (a[i], b[np.r_[i[1:] - 1, len(b) - 1]])
    return o
def inside(m, ch, p):
    if ch not in m: return np.zeros(len(p), bool)
    a, b = m[ch]; j = np.searchsorted(a, p, "right") - 1; return (j >= 0) & (p < b[np.maximum(j, 0)])
def touch(c, s, e, m):
    r = np.zeros(len(c), bool)
    for ch in m: q = np.flatnonzero(c == ch); a, b = m[ch]; r[q] = np.searchsorted(a, e[q], "left") > np.searchsorted(b, s[q], "right")
    return r
def rd_(f, lim=None):
    D = pd.read_csv(f, sep="\t", header=None); D = D if lim is None else D[(D[7] > 5) & (D[8] > 2)] if lim == "std" else D[D[8] >= -np.log10(.05)]; return D[0].astype(str).values, D[1].values, D[2].values
def get(t, src):
    if src == "chip": P = [rd_(f) for f in ([GA_[t][1]] if t in GA_ else GB_[t][0])]
    else: f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = [rd_(f, src)] if os.path.exists(f) and os.path.getsize(f) else []
    return tuple(np.concatenate([x[k] for x in P]) for k in range(3)) if P else (np.array([], str), np.array([], np.int64), np.array([], np.int64))
def one(a_):
    t, src = a_; X = None
    if src == "chip" and t in RD: z = np.load(f"{CS}/{t}.npz"); X = {ch: z[ch] for ch in CHS}
    if src == "own": X, _ = ends(f"{FR}/TF.{t}.bed.gz")
    rows = []
    for k in (("chip",) if src == "chip" else ("own", "std")):
        c, s, e = get(t, k); h = np.isin(c, CHS); c, s, e = c[h], s[h], e[h]; on = touch(c, s, e, ME); q = dict(TF=t, peaks_from={"chip": "ChIP-seq", "own": "ours, q 0.05", "std": "ours, p 1e-5 and q 1e-2"}[k], peaks=len(c), on_candidate_elements=int(on.sum()), off_candidate_elements=int((~on).sum()), on_pct=100 * on.mean() if len(c) else np.nan, reads_in_peaks=np.nan, reads_on_elements_pct=np.nan)
        if X is not None: m = merged(c, s, e); Y = [(inside(m, ch, X[ch]), inside(ME, ch, X[ch])) for ch in CHS]; n1, n2 = sum(int(y.sum()) for y, _ in Y), sum(int((y & o_).sum()) for y, o_ in Y); q.update(reads_in_peaks=int(n1), reads_on_elements_pct=100 * n2 / n1 if n1 else np.nan)
        rows.append(q)
    return rows
if __name__ == "__main__":
    h = subprocess.run(["samtools", "view", "-H", RD["SETDB1"][0]], capture_output=True, text=True).stdout; assert "SN:chr1\tLN:248956422" in h and len(EL) == 142706; ME = merged(EL.chr.values.astype(str), EL.start.values, EL.end.values); bp = sum((b - a).sum() for a, b in ME.values()); print(f"@@REF candidate elements {len(EL)}, {bp / 1e6:.1f} Mb, {100 * bp / 3.1e9:.2f} % of the genome", flush=True)
    G4 = [["chr1", "chr6", "chr11", "chr16", "chr21"], ["chr2", "chr7", "chr12", "chr17", "chr22"], ["chr3", "chr8", "chr13", "chr18", "chrX"], ["chr4", "chr9", "chr14", "chr19"], ["chr5", "chr10", "chr15", "chr20", "chrY"]]; assert set(sum(G4, [])) >= set(CHS); J = [(t, f, [c for c in g if c in CHS]) for t, fs in RD.items() if not os.path.exists(f"{CS}/{t}.npz") for f in fs for g in G4]
    with Pool(NC) as p:
        XX = {}; [XX.setdefault(t, []).append(d) for t, d in p.imap_unordered(bam, J)]
        for t, l in XX.items(): np.savez(f"{CS}/{t}.npz", **{ch: np.sort(np.concatenate([d[ch] for d in l if ch in d] or [np.array([], np.int64)])) for ch in CHS}); print(t, "reads", sum(len(v) for d in l for v in d.values()), flush=True)
    with Pool(NC) as p: D = pd.DataFrame([r for x in p.imap_unordered(one, [(t, "chip") for t in CT] + [(t, "own") for t in TFS]) for r in x]).sort_values(["peaks_from", "TF"])
    D.to_csv(f"{OB}/peaks_on_candidate_elements.tsv", sep="\t", index=False); print("@@POOLED")
    for n, k, ts in (("19 ChIP TFs", "ChIP-seq", CT), *((g, k, ts) for g, ts in (("19 ChIP TFs", CT), ("77 TFs", TFS)) for k in ("ours, q 0.05", "ours, p 1e-5 and q 1e-2"))):
        q = D[(D.peaks_from == k) & D.TF.isin(ts) & (D.peaks > 0)]; f = lambda s: f"{s.median():.1f} ({s.min():.1f}-{s.max():.1f})"; print(f"{n}|{k}|TFs {len(q)}|peaks {f(q.peaks)}|on {f(q.on_candidate_elements)}|off {f(q.off_candidate_elements)}|on % {f(q.on_pct)}|all peaks on % {100 * q.on_candidate_elements.sum() / q.peaks.sum():.1f}|reads on % {f(q.reads_on_elements_pct)} in {q.reads_on_elements_pct.notna().sum()} TFs")
    print("@@PERTF"); print(D.round(1).to_csv(sep="|", index=False)); print("done")
