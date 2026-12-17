# m84 (SPEC.md, "Side test: ChIP-seq at our read depth"), step 1: strength lists from ChIP-seq reads at full depth and drawn down to our read number, with the ChIP-seq peaks and with peaks called by our rule.
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def run1(a):")]); OUT = f"{R}/m84_redo/out/chip_depth"; import shutil, tempfile; os.makedirs(OUT, exist_ok=True); ND_ = 5; RN = "within 100 kb"
def call(X, tag):  # our peak rule on read ends
    d = tempfile.mkdtemp(dir=OUT); f = f"{d}/r.bed"
    with open(f, "w") as h:
        for ch in CHS: h.write("".join(f"{ch}\t{x}\t{x + 1}\t.\t0\t+\n" for x in X[ch].tolist()))
    subprocess.run(f"env -u PYTHONPATH PATH=/work/users/d/y/dyy12/conda/envs/atac/bin:$PATH macs2 callpeak -t {f} -f BED -g hs -p 0.01 --nomodel --shift -75 --extsize 150 --keep-dup all --call-summits -n x --outdir {d} 2> {OUT}/{tag}.macs2.log", shell=True, check=True); P = pd.read_csv(f"{d}/x_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 2, 8, 9]); P = P[P[8] >= -np.log10(.05)]; shutil.rmtree(d); return P[0].values.astype(str), (P[1] + P[9]).values.astype(np.int64), len(P[[0, 1, 2]].drop_duplicates())
def lst(X, n, c, p, i): E = el(c, p); r = cnt(X, E["c"], E["s"], E["e"]); pk = has(E, c, p); L_, q = lists(E, r / n * 1e6, r >= 5, i, pk); return L_[RN], dict(elements_usable=int((r >= 5).sum()), usable_with_peak=int(((r >= 5) & pk).sum()), genes_with_score=q[f"{RN}|genes"], tied_at_cut=q[f"{RN}|tied_at_cut"], reads_in_peaks_pct=100 * r[pk].sum() / n)
def job(t):
    i = TFS.index(t); X, n = bam_ends(GA_[t][0]); pf = intervals(GA_[t][1]); c, p, _ = peaks(GA_[t][1], GA_[t][2]); npk = len(pf[0]); Y, m = ends(f"{FR}/TF.{t}.bed.gz"); o, rows = {}, []
    def add(v, k, X_, n_, c_, p_, np_): M, q = lst(X_, n_, c_, p_, i); o[f"{v}|{k}|{t}"] = M; rows.append(dict(TF=t, version=v, draw=k, reads=n_, peaks=np_, **q)); print(rows[-1], flush=True)
    add("c", 0, X, n, c, p, npk); q = call(X, f"{t}_full"); add("d", 0, X, n, *q)
    off = np.cumsum([0] + [len(X[ch]) for ch in CHS]); assert off[-1] == n and n >= m
    for k in range(ND_):
        z = np.zeros(n, bool); z[np.random.default_rng([20262800 + k, i]).choice(n, m, replace=False)] = True; S = {ch: X[ch][z[off[j]:off[j + 1]]] for j, ch in enumerate(CHS)}; add("a", k, S, m, c, p, npk); q = call(S, f"{t}_{k}"); add("b", k, S, m, *q)
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 2, 8, 9]); P = P[P[8] >= -np.log10(.05)]; add("ours", 0, Y, m, P[0].values.astype(str), (P[1] + P[9]).values.astype(np.int64), len(P[[0, 1, 2]].drop_duplicates())); assert (o[f"ours|0|{t}"] == np.load(f"{R}/m84_redo/out/strength_ranking/lists.npz")[f"own|{RN}"][i]).all(), t
    if t == "CTCF": q = call(Y, "CTCF_ours_check"); print("@@CHECK our CTCF peaks called here", q[2], "lab file", rows[-1]["peaks"], flush=True)
    return o, rows
if __name__ == "__main__":
    setup()
    with Pool(6) as p: RS = p.map(job, list(GA_), chunksize=1)
    o = {}; [o.update(x[0]) for x in RS]; np.savez_compressed(f"{OUT}/lists.npz", genes=np.array(UG), **o); pd.DataFrame([r for x in RS for r in x[1]]).to_csv(f"{OUT}/counts.tsv", sep="\t", index=False); print("done")
