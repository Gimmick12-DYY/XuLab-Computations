# m80 (SPEC.md) shared loaders: gene universe, peaks, edges, pairs, knockdown.
import gzip, os, re
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; X = "/work/users/d/y/dyy12/XuLab"
src = open(f"{R}/m38_link_rules/m38.py").read(); exec(src[:src.index("T25 = pd.read_csv")])  # UG, gi, NG, EL, L, Le, Lg, Ls, elem_of, TSSc, TSSp, TB, V, NB
B = f"{R}/m80_gene_locus_multitf"; O = f"{B}/out"
TFS79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]

def peaks(t):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
    if not os.path.exists(f) or os.path.getsize(f) == 0: return pd.DataFrame(columns=["c", "s", "e", "sig", "q", "p", "el"])
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 6, 8, 9], names=["c", "s", "e", "sig", "q", "off"]); P = P[P.q >= -np.log10(0.05)].reset_index(drop=True); P["p"] = P.s + P.off; P["el"] = elem_of(P.c.values.astype(str), P.p.values); return P

def edges(t):
    f = f"{X}/cobinding/work/ourrun_k50/{t}/{t}.peak_edges.tsv" if t != "RBBP4" else f"{X}/cobinding/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"
    if not os.path.exists(f): return None
    E = pd.read_csv(f, sep="\t"); E = E[E.qval <= .05]; a = E.peak1.str.extract(r"(.+):(\d+)-(\d+)"); b = E.peak2.str.extract(r"(.+):(\d+)-(\d+)")
    D = pd.DataFrame({"c": a[0].values, "c2": b[0].values, "m1": (a[1].astype(int) + a[2].astype(int)).values // 2, "m2": (b[1].astype(int) + b[2].astype(int)).values // 2, "coaccess": E.coaccess.values, "qval": E.qval.values})
    D = D[(D.c == D.c2) & ((D.m1 - D.m2).abs() > 25000)].drop(columns="c2"); lo, hi = D[["m1", "m2"]].min(axis=1), D[["m1", "m2"]].max(axis=1); D["m1"], D["m2"] = lo, hi; return D.reset_index(drop=True)

def pairs():
    C = pd.read_csv(f"{X}/complex_screen/candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t"); cand, kn = C.candidate.astype(str) == "True", C.known.astype(str) == "True"; assert (cand.sum(), kn.sum()) == (1198, 38) and (cand ^ kn).all()
    return {tuple(sorted((a, b))): ("candidate" if x else "known", float(p)) for a, b, x, p in zip(C.tf_a, C.tf_b, cand, C.best_pct)}

def knockdown():
    """All-cell benchmark (m82): TFs, signed z (TF x gene), own gene and untested genes NaN."""
    M = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); assert (M["genes"].astype(str) == np.array(UG).astype(str)).all(); return list(M["tfs"].astype(str)), np.where(M["OK"], M["Z"], np.nan).astype(float)

def gtf():
    """Ensembl canonical protein-coding transcripts: gene -> chrom, strand, start, end, exons; all protein-coding transcripts per gene; plus all exons and TSSs (basic set)."""
    G, EX, TS, AL = {}, [], [], {}
    at = lambda s, k: (re.search(k + r' "([^"]+)"', s) or [None, ""])[1]
    for l in gzip.open(f"{X}/data/gencode_v46/gencode.v46.basic.annotation.gtf.gz", "rt"):
        if l[0] == "#": continue
        f = l.rstrip("\n").split("\t")
        if f[2] not in ("exon", "transcript", "CDS"): continue
        s, e = int(f[3]) - 1, int(f[4])
        if f[2] == "exon": EX.append((f[0], s, e))
        if f[2] == "transcript": TS.append((f[0], s if f[6] == "+" else e - 1))
        if at(f[8], "gene_type") != "protein_coding": continue
        if at(f[8], "transcript_type") == "protein_coding":
            q = AL.setdefault(at(f[8], "gene_name"), {}).setdefault((f[0], at(f[8], "transcript_id")), dict(c=f[0], strand=f[6], s=s, e=e, exons=[], cds=[]))
            if f[2] == "transcript": q["s"], q["e"] = s, e
            else: q["exons" if f[2] == "exon" else "cds"].append((s, e))
        if "Ensembl_canonical" not in f[8]: continue
        g = G.setdefault(at(f[8], "gene_name"), dict(c=f[0], strand=f[6], s=s, e=e, exons=[], cds=[]))
        if g["c"] != f[0]: continue
        if f[2] == "transcript": g["s"], g["e"] = s, e
        elif f[2] == "exon": g["exons"].append((s, e))
        else: g["cds"].append((s, e))
    return G, AL, pd.DataFrame(EX, columns=["c", "s", "e"]).drop_duplicates(), pd.DataFrame(TS, columns=["c", "p"]).drop_duplicates()

def model(G, AL, name, c, tss):
    """Transcript drawn for the target gene: canonical if it starts within 1 kb of the link TSS, else the protein-coding one starting nearest to it."""
    d = lambda q: abs((q["s"] if q["strand"] == "+" else q["e"]) - tss); q = G.get(name)
    if q and q["c"] == c and d(q) <= 1000: return q
    A = [v for v in AL.get(name, {}).values() if v["c"] == c]; return min(A, key=lambda v: (d(v), v["s"] - v["e"])) if A else None
