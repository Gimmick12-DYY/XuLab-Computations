# m85 (SPEC.md, amendment 3): genome version of every ChIP file used as ABC input. Every peak file read as hg38 and again after hg19 -> hg38 conversion (Ensembl coordinate blocks).
import os, sys, glob, subprocess; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; B = f"{X}/regulatome/m85_weak_signal"; s = open(f"{B}/m85_abc.py").read(); sys.argv = ["x", "chip"]; g = {}; exec(s[:s.index('if __name__ == "__main__":\n    setup()')], g); O = f"{B}/out/build_check"
FA = f"{X}/downstream/cache/hg38.fa"; S38 = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FA + ".fai")}; CH = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
L19 = dict(zip(CH, [249250621, 243199373, 198022430, 191154276, 180915260, 171115067, 159138663, 146364022, 141213431, 135534747, 135006516, 133851895, 115169878, 107349540, 102531392, 90354753, 81195210, 78077248, 59128983, 63025520, 48129895, 51304566, 155270560, 59373566]))
A = pd.read_csv(f"{X}/data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None); AT = {}
for c, q in A.groupby(0): AT[c] = (np.sort(q[1].values), np.sort(q[2].values))
BL = pd.read_csv(f"{O}/hg19_to_hg38_blocks.tsv", sep="\t", header=None, names=["c", "s", "e", "c2", "s2", "e2", "st"]); BL = {c: q.sort_values("s") for c, q in BL.groupby("c")}
fai = {l.split("\t")[0]: [int(v) for v in l.split("\t")[1:5]] for l in open(FA + ".fai")}; fh = open(FA, "rb")
def isN(c, p): L, o, b, w = fai[c]; return True if p >= L else (fh.seek(o + p // b * w + p % b), fh.read(1) in b"Nn")[1]
def inA(D):
    h = 0
    for c, q in D.groupby("c"):
        if c in AT: a, b = AT[c]; h += int((np.searchsorted(a, q.e.values, "left") > np.searchsorted(b, q.s.values, "right")).sum())
    return 100 * h / max(len(D), 1)
def lift(D):
    out = []
    for c, q in D.groupby("c"):
        b = BL[c]; m = ((q.s + q.e) // 2).values; i = np.searchsorted(b.s.values, m, "right") - 1; ok = (i >= 0) & (m < b.e.values[np.maximum(i, 0)]); i = i[ok]; q = q[ok]; m = m[ok]; k = m - b.s.values[i]; p = np.where(b.st.values[i] == 1, b.s2.values[i] + k, b.e2.values[i] - 1 - k); w = ((q.e - q.s) // 2).values; out.append(pd.DataFrame(dict(c=b.c2.values[i], s=p - w, e=p + w + 1)))
    return pd.concat(out) if out else D.iloc[:0]
man = pd.read_csv(f"{X}/data/benchmark_alternatives/manifest.tsv", sep="\t", dtype=str); url = man.dropna(subset=["local path"]).drop_duplicates("local path").set_index("local path")["source URL"]; R = []
FS = [(t, v[1]) for t, v in g["GA_"].items()] + [(t, f) for t, v in g["GB_"].items() for f in v[0]] + [("ZNF282 called again", f"{B}/out/hg38_fix/ZNF282_hg38_peaks.narrowPeak")]
for t, f in FS:
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2]); D.columns = ["c", "s", "e"]; D["c"] = D.c.astype(str); n0 = len(D); D = D[D.c.isin(CH)].astype({"s": int, "e": int}); l = lift(D); m = ((D.s + D.e) // 2).values; N = sum(isN(c, p) for c, p in zip(D.c.values, m)); nm = lambda a, b: int(((D.c == "chr1") & (D.e > a) & (D.s < b)).sum())
    R.append(dict(TF=t, file=os.path.basename(f), peaks=len(D), past_hg38_end=int((D.e > D.c.map(S38)).sum()), past_hg19_end=int((D.e > D.c.map(L19)).sum()), in_hg38_N=N, chr1_MT_copy_hg38=nm(628000, 635500), chr1_MT_copy_hg19=nm(563400, 570900), ATAC_as_hg38=inA(D), lifted_pct=100 * len(l) / len(D), ATAC_after_lift=inA(l), url=str(url.get(f, ""))[:110])); print(*[f"{v:.1f}" if isinstance(v, float) else v for v in R[-1].values()], sep=" | ", flush=True)
R = pd.DataFrame(R); st = "/work/users/d/y/dyy12/conda/envs/atac/bin/samtools"; H = []
for t, v in g["GA_"].items():
    for b in v[0]: h = subprocess.run([st, "view", "-H", b], capture_output=True, text=True).stdout.split("\n"); c1 = [x for x in h if x.startswith("@SQ") and "SN:chr1\t" in x + "\t"]; pg = [x for x in h if x.startswith("@PG")][:1]; ln = int(c1[0].split("LN:")[1].split("\t")[0]); H.append(dict(TF=t, file=os.path.basename(b), chr1_length=ln, build="hg38" if ln == 248956422 else "hg19" if ln == 249250621 else "other", program=pg[0][:260] if pg else "")); print("BAM", *H[-1].values(), sep=" | ", flush=True)
with pd.ExcelWriter(f"{O}/chip_genome_versions.xlsx", engine="openpyxl") as w: R.to_excel(w, sheet_name="peak_files", index=False); pd.DataFrame(H).to_excel(w, sheet_name="read_files", index=False)
print("done")
