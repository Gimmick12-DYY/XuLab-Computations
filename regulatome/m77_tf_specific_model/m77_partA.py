# m77 (SPEC.md) part A: actual vs actual split halves; promoter motif and bulk ChIP as reference predictors; m76 predictions on the same TFs.
import sys, os, glob, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
from m77_stats import *
from multiprocessing import Pool
X_ = "/work/users/d/y/dyy12/XuLab"; BA = f"{X_}/data/benchmark_alternatives"; AZ = np.abs(Z); ALL = range(NT)
D = np.load(f"{R}/m75_simple_binding_correlation/out/response_halves.npz", allow_pickle=True); assert (D["tfs"].astype(str) == TFS).all() and (D["genes"].astype(str) == UG).all(); H = D["H"]; NS = H.shape[1]
def one(s):
    def m(a, b): return np.array([[spear(a[i, g], b[j, g]) for j in ALL for g in [OK[i] & OK[j] & np.isfinite(a[i]) & np.isfinite(b[j])]] for i in ALL])
    a, b = H[0, s].astype(float), H[1, s].astype(float); return m(a, b), m(specific(a)[0], specific(b)[0])
with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: r = p.map(one, range(NS), chunksize=1)
A1 = np.mean([x[0] for x in r], 0); A1s = np.mean([x[1] for x in r], 0); print("A1 done", flush=True)
PA = per_tf(A1, ALL, "actual_vs_actual"); setA = [ix[t] for t in PA.TF[PA.row_rank <= 5]]; set1 = [ix[t] for t in PA.TF[PA.row_rank == 1]]
# motif
fd = f"{R}/m9_abc_diagnosis/work/fimo"; gi = {g: k for k, g in enumerate(UG)}; scanned = {l.split("\t")[3] for l in open(f"{R}/m9_abc_diagnosis/work/promoters.bed")}; print("genes without a scanned promoter", int(sum(g not in scanned for g in UG)))
MO = np.zeros((NT, len(UG))); MP = np.ones((NT, len(UG))); mr = []
for i, t in enumerate(TFS):
    f = f"{fd}/{t}.tsv"
    if not os.path.exists(f): continue
    q = pd.read_csv(f, sep="\t", header=None, names=["m", "g", "s", "p"]); q = q[~q.m.str.contains("_shuf") & q.g.isin(gi)]; k = q.g.map(gi).values; MO[i] = q.s.min() - 1; MO[i, k] = q.s.values; MP[i, k] = q.p.values; mr.append(i)
# bulk ChIP
man = pd.read_csv(f"{BA}/manifest.tsv", sep="\t", dtype=str); cl = man[man.source == "chipatlas"].set_index("accession")["cell line as stated"].to_dict()
NB = f"{R}/m2c_abc_canonical/results/HEK293T_hicfixed"; GL = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss"]).drop_duplicates("name", keep="last").set_index("name").reindex(UG); CH = GL.chr.values.astype(str); TS = GL.tss.values.astype(np.int64)
def near(f):
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 6, 9], names=["c", "s", "v", "o"]); v = np.zeros(len(UG)); pos = (P.s + P.o).values
    for c, idx in P.groupby("c").indices.items():
        g = np.flatnonzero(CH == c); o = np.argsort(pos[idx]); x = pos[idx][o]; cs = np.r_[0, np.cumsum(P.v.values[idx][o])]; v[g] = cs[np.searchsorted(x, TS[g] + 10000, "right")] - cs[np.searchsorted(x, TS[g] - 10000, "left")]
    return v, len(P)
BC = np.zeros((NT, len(UG))); br, src = [], []
for i, t in enumerate(TFS):
    fs = [f for f in sorted(glob.glob(f"{BA}/chipatlas/{t}/*.05.bed")) if os.path.getsize(f)]; lab = [cl.get(os.path.basename(f).split(".")[0], "?") for f in fs]
    if "HEK293T" in lab: fs = [f for f, l in zip(fs, lab) if l == "HEK293T"]; line = "HEK293T"
    elif fs: line = "/".join(sorted(set(lab)))
    if t == "ZNF282" and not fs: fs = [f"{X_}/data/ZNF282_HEK293_peaks.bed"]; line = "HEK293T (ChIP-exo)"
    if not fs: continue
    vs = [near(f) for f in fs]; BC[i] = np.mean([rankdata(v) for v, _ in vs], 0); br.append(i); src.append(dict(TF=t, cell_line=line, files=len(fs), peaks_median=int(np.median([n for _, n in vs])), genes_with_signal_median=int(np.median([(v > 0).sum() for v, _ in vs])), accessions=";".join(os.path.basename(f).split(".")[0] for f in fs)))
SRC = pd.DataFrame(src); print(SRC.to_string(index=False), flush=True)
m76 = np.load(f"{R}/m76_stage2_prediction_matrix/out/matrix.npz", allow_pickle=True); r76 = [ix[t] for t in m76["rows"].astype(str)]
VER = {"actual_vs_actual": (A1, list(ALL)), "actual_vs_actual_specific": (A1s, list(ALL)), "motif_signed": (mat(MO, Z, mr, False), mr), "motif_abs": (mat(MO, AZ, mr, False), mr), "bulk_chip_signed": (mat(BC, Z, br, False), br), "bulk_chip_abs": (mat(BC, AZ, br, False), br), "m76_P1": (m76["P1_linked"], r76), "m76_P3": (m76["P3_linked"], r76)}
G = {"all": set(ALL), "A1 top 5": set(setA), "A1 rank 1": set(set1), "dev": {i for i in ALL if SET[i] == "development"}, "test": {i for i in ALL if SET[i] != "development"}, "motif TFs": set(mr), "motif TFs in A1 top 5": set(mr) & set(setA), "bulk ChIP TFs": set(br), "bulk ChIP TFs in A1 top 5": set(br) & set(setA)}
ST, PT = [], []
for v, (M, rows) in VER.items(): a, b = stats(M, rows, v, G); ST += a; PT.append(b)
ST, PT = pd.DataFrame(ST), pd.concat(PT, ignore_index=True)
np.savez_compressed(f"{O}/partA.npz", tfs=TFS, setA=setA, set1=set1, motif=MO, motif_p=MP, motif_rows=mr, chip=BC, chip_rows=br, **{f"M_{k}": v[0] for k, v in VER.items()}, **{f"rows_{k}": v[1] for k, v in VER.items()}); ST.to_csv(f"{O}/partA_stats.tsv", sep="\t", index=False); PT.to_csv(f"{O}/partA_per_tf.tsv", sep="\t", index=False); SRC.to_csv(f"{O}/partA_chip_sources.tsv", sep="\t", index=False)
pd.DataFrame(np.rint(A1 * 1000).astype(int), TFS, TFS).rename_axis("TF").to_csv(f"{O}/matrix_actual_vs_actual_x1000.tsv", sep="\t")
pd.set_option("display.width", 320); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 40)
print("rank 1:", [TFS[i] for i in set1]); print("top 5:", [TFS[i] for i in setA]); print(ST.round(4).to_string(index=False)); print(PT.round(4).to_string(index=False)); print("done")
