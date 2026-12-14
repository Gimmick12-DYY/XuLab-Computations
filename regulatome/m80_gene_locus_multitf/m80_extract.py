# m80 (SPEC.md): read tracks, ATAC, ChromHMM and own-motif hits for the picked loci -> out/tracks.npz, out/motif_hits.tsv
import gzip, json, re, subprocess
import numpy as np, pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; B = f"{X}/regulatome/m80_gene_locus_multitf"; O = f"{B}/out"; V = "/vast/som/xujie_lab/TAGATG-293T/bigwig"
PK = json.load(open(f"{O}/picks.json")); TR = {}; PAD = 1000
def add(key, f):
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category"}); p = np.where(D.st.values == "+", D.s.values, D.e.values - 1); c = D.c.astype(str).values; TR[f"{key}|total"] = np.array([len(D)])
    for k in PK:
        if key != "ATAC" and key not in k["shown"]: continue
        m = (c == k["chrom"]) & (p >= k["a"] - PAD) & (p < k["b"] + PAD); TR[f"{key}|{k['gene']}"] = np.sort(p[m])
for t in sorted({t for k in PK for t in k["shown"]}): add(t, f"{V}/fragment/TF.{t}.bed.gz"); print(t, TR[f"{t}|total"], flush=True)
add("ATAC", f"{X}/regulatome/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz"); np.savez_compressed(f"{O}/tracks.npz", **TR)
C = pd.read_csv(f"{X}/data/HEK293T_chromHMM18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "state"])
pd.concat([C[(C.c == k["chrom"]) & (C.e > k["a"]) & (C.s < k["b"])].assign(gene=k["gene"]) for k in PK]).to_csv(f"{O}/chromhmm.tsv", sep="\t", index=False)
# own known motifs of the shown TFs, by name (H12CORE id, JASPAR name or Codebook TF name)
T = open(f"{X}/complex_screen/pair_motif_composite/db/known.meme").read(); i = T.index("MOTIF"); head, body = T[:i], re.split(r"(?=^MOTIF )", T[i:], flags=re.M); out, own = [], {}
for t in sorted({t for k in PK for t in k["shown"]}):
    for b in body:
        w = b.split("\n", 1)[0].split()
        if len(w) < 2: continue
        if t in (w[1], w[1].split(".")[0]) or (len(w) > 2 and w[1].startswith("MA") and t == w[2].upper()): own.setdefault(t, []).append(w[1]); out.append(b)
open(f"{O}/own_motifs.meme", "w").write(head + "".join(dict.fromkeys(out))); print({t: len(v) for t, v in own.items()})
FA = "/vast/som/xujie_lab/Ref/hg38/GRCh38.primary_assembly.genome.fa"; idx = {l.split("\t")[0]: list(map(int, l.split("\t")[1:5])) for l in open(FA + ".fai")}
with open(FA, "rb") as fh, open(f"{O}/zoom.fa", "w") as g:
    for k in PK:
        L, off, lb, lw = idx[k["chrom"]]; s, e = k["zoom"]["s"], k["zoom"]["e"]; fh.seek(off + s // lb * lw + s % lb); q = fh.read((e - s) * 2).replace(b"\n", b"")[:e - s].decode().upper(); g.write(f">{k['set']}_{k['gene']}\n{q}\n")
bg = f"{X}/complex_screen/pair_motif_composite/reversed/bins.bg"
r = subprocess.run(f"module load meme/5.5.7 >/dev/null 2>&1; fimo --thresh 1e-4 --text --bfile {bg} {O}/own_motifs.meme {O}/zoom.fa", shell=True, capture_output=True, text=True, executable="/bin/bash"); print(r.stderr[-500:]); assert r.returncode == 0
rows = [l.split("\t") for l in r.stdout.strip().split("\n")]; F = pd.DataFrame(rows[1:], columns=rows[0]); rev = {}
for t, v in own.items():
    for m in v: rev.setdefault(m, []).append(t)
ZS = {f"{k['set']}_{k['gene']}": k for k in PK}; res = []
for x in F.itertuples():
    k = ZS[x.sequence_name]
    for t in rev.get(x.motif_id, []):
        if t in k["shown"]: res.append((k["gene"], t, x.motif_id, k["zoom"]["s"] + int(x.start) - 1, k["zoom"]["s"] + int(x.stop), x.strand, float(x.score), float(x[F.columns.get_loc("p-value") + 1]), x.matched_sequence))
M = pd.DataFrame(res, columns=["gene", "tf", "motif", "s", "e", "strand", "score", "p", "seq"]).sort_values(["gene", "tf", "p"]); M["best"] = ~M.duplicated(["gene", "tf"]); M.to_csv(f"{O}/motif_hits.tsv", sep="\t", index=False); print(M[M.best].to_string()); print("done")
