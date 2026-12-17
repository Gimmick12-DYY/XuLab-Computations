# m84 (SPEC.md, "Sites called against the other TFs"), step 1: MACS2 per TF with the pooled reads of the other 76 TFs as control, and without control, settings of the lab peak calls.
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def lists(")]); import shutil; OP = f"{R}/m84_redo/out/pool_sites"; RB, PK = f"{OP}/reads_tmp", f"{OP}/peaks"; [os.makedirs(f"{d}", exist_ok=True) for d in (RB, f"{PK}/pool", f"{PK}/none")]
def dump(t):
    X, n = ends(f"{FR}/TF.{t}.bed.gz")
    with open(f"{RB}/{t}.bed", "w") as h:
        for ch in CHS: h.write("".join(f"{ch}\t{x}\t{x + 1}\t.\t0\t+\n" for x in X[ch].tolist()))
    return t, sum(len(v) for v in X.values())
def call(a):
    k, t = a; o = f"{PK}/{k}/{t}.narrowPeak"
    if os.path.exists(o): return a
    d = f"{OP}/tmp_{k}_{t}"; os.makedirs(d, exist_ok=True); c = " -c " + " ".join(f"{RB}/{u}.bed" for u in TFS if u != t) if k == "pool" else ""
    subprocess.run(f"env -u PYTHONPATH TMPDIR={d} PATH=/work/users/d/y/dyy12/conda/envs/atac/bin:$PATH macs2 callpeak -t {RB}/{t}.bed{c} -f BED -g hs -p 0.01 --nomodel --shift -75 --extsize 150 --keep-dup all --call-summits -n x --outdir {d} --tempdir {d} 2> {PK}/{k}/{t}.log", shell=True, check=True); shutil.move(f"{d}/x_peaks.narrowPeak", o); shutil.rmtree(d); print(k, t, sum(1 for _ in open(o)), flush=True); return a
if __name__ == "__main__":
    with Pool(NC) as p: N = dict(p.map(dump, TFS, chunksize=1))
    assert len(N) == 77; pd.Series(N).to_csv(f"{OP}/reads.tsv", sep="\t", header=False); print("reads", sum(N.values()), flush=True)
    with Pool(NC) as p: [None for _ in p.imap_unordered(call, [("none", t) for t in TFS] + [("pool", t) for t in sorted(TFS, key=lambda t: -N[t])], chunksize=1)]
    shutil.rmtree(RB); print("done")
