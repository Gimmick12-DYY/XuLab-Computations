# m88: one-by-one check of every example. Own motif within 100 bp of the site middle, distinct read positions and cells, the genes around the site in the same knockdown, other sites of the TF for the gene.
import sys, re, subprocess, tempfile; sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf")
from m80_common import *
from multiprocessing import Pool
O = f"{R}/m88_example_search/out"; FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; FA = f"{X}/downstream/cache/hg38.fa"; FIMO = "/nas/longleaf/rhel9/apps/meme/5.5.7/bin/fimo"; s_ = open(f"{R}/m86_own_motif/m86_motif.py").read(); exec("import os\n" + s_[s_.index("from scipy.stats"):s_.index("def blk(")])
O = f"{R}/m88_example_search/out" + (f"/{sys.argv[1]}" if len(sys.argv) > 1 else ""); C = pd.read_csv(f"{O}/examples_all.tsv", sep="\t"); A = pd.read_csv(f"{O}/annotated_links.tsv.gz", sep="\t"); M = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z, OK, T, G = np.nan_to_num(M["Z"]), M["OK"], list(M["tfs"].astype(str)), M["genes"].astype(str); LFC = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]
RS = pd.read_csv(f"{X}/paper_figures/figure3/source_data/refseq_select_tss.tsv.gz", sep="\t").drop_duplicates("gene"); RS["g"] = RS.gene.map({g: k for k, g in enumerate(G)}); MR, MB, HD = motifs(); idx = {l.split("\t")[0]: [int(x) for x in l.split("\t")[1:5]] for l in open(FA + ".fai")}
def seq(c, s, e):
    n, o, w, b = idx[c]
    with open(FA, "rb") as f: f.seek(o + s // w * b + s % w); return f.read(e - s + (e - s) // w + 3).replace(b"\n", b"")[:e - s].decode().upper()
def one(t):
    D = C[C.TF == t]; F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "s", "e", "cell", "st"]); F["p"] = np.where(F.st == "+", F.s, F.e - 1); out = []
    for ix, r in D.iterrows():
        q = F[(F.c == r.chrom) & (F.p >= r.start) & (F.p < r.end)]; mid = int(q.p.median()); d = dict(ix=ix, distinct_positions=len(q[["p", "st"]].drop_duplicates()), cells=q.cell.nunique(), own_reads_50kb=int(((F.c == r.chrom) & ((F.p - r.mid).abs() < 25000)).sum()), motif="none known")
        if t in MR:
            with tempfile.TemporaryDirectory() as td: open(f"{td}/m", "w").write("\n".join(HD + MB[MR[t][0]]) + "\n"); open(f"{td}/f", "w").write(f">x\n{seq(r.chrom, mid - 150, mid + 150)}\n"); h = subprocess.run([FIMO, "--text", "--no-qvalue", "--thresh", "1e-3", "--bfile", "--motif--", "--verbosity", "1", f"{td}/m", f"{td}/f"], capture_output=True, text=True).stdout.strip().split("\n")[1:]
            p = [float(x.split("\t")[7]) for x in h if x]; d["motif"] = f"{min(p):.0e}" if p else "no"
        n = RS[(RS.chrom == r.chrom) & ((RS.tss - r.mid).abs() < 300000)].copy(); n["d"] = (n.tss - r.mid).abs(); n = n.sort_values("d"); d["nearest_gene"] = f"{n.gene.iloc[0]} {n.d.iloc[0] // 1000:.0f}kb" if len(n) else "-"; k = n.dropna(subset=["g"]); k = k[OK[T.index(t), k.g.astype(int)]]; z = Z[T.index(t), k.g.astype(int)]; d["tested_genes_300kb"] = len(k); d["closer_tested_genes"] = int((k.d < abs(r.refseq_start - r.mid)).sum()); d["others_moving"] = ", ".join(f"{g} {v:+.1f}" for g, v in zip(k.gene, z) if abs(v) >= 2.5 and g != r.gene); d["genes_linked_to_site"] = ", ".join(A[(A.TF == t) & (A.chrom == r.chrom) & ((A.mid - r.mid).abs() < 500)].gene.unique()[:6]); d["sites_of_TF_for_gene"] = len(A[(A.TF == t) & (A.gene == r.gene)].drop_duplicates("mid")); out.append(d)
    return out
if __name__ == "__main__":
    with Pool(8) as p: K = pd.DataFrame(sum(p.map(one, C.TF.unique(), chunksize=1), [])).set_index("ix")
    C = C.join(K); C.to_csv(f"{O}/examples_checked.tsv", sep="\t", index=False); kd = pd.Series({t: LFC[i, np.flatnonzero(G == t)[0]] if (G == t).any() else np.nan for i, t in enumerate(T)}); print("own gene fold change", (2 ** kd.reindex(C.TF.unique())).round(2).to_dict()); print("genes with |z| over 2.5 per TF", {t: int((OK[T.index(t)] & (abs(Z[T.index(t)]) >= 2.5)).sum()) for t in C.TF.unique()})
    v = ["points", "TF", "gene", "chrom", "mid", "distance", "own_reads", "distinct_positions", "cells", "motif", "fold_change", "z", "nearest_gene", "tested_genes_300kb", "closer_tested_genes", "others_moving", "genes_linked_to_site", "sites_of_TF_for_gene"]; print(C[v].groupby("TF").head(22).round(2).to_csv(sep="|", index=False)); print("done")
