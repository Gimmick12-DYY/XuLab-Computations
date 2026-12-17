# m87 (SPEC.md, amendment 1): checks on every candidate (exon reads, promoter peak, Cicero edge), filters, table.
import sys; sys.argv = ["x"]; sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf")
from m80_common import *
O = f"{R}/m87_locus_examples/out"; FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; D = pd.read_csv(f"{O}/candidates.tsv", sep="\t"); _, _, EX, _ = gtf(); rows = []
for t, d in D.groupby("TF"):
    F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"]); F = F[F.c.isin(set(d.chrom))]; F["p"] = np.where(F.st == "+", F.s, F.e - 1); P = peaks(t); E = edges(t)
    for r in d.itertuples():
        p = F.p.values[(F.c == r.chrom) & (F.p >= r.start) & (F.p < r.end)]; m = np.zeros(r.end - r.start, bool)
        for a, b in EX[(EX.c == r.chrom) & (EX.s < r.end) & (EX.e > r.start)][["s", "e"]].values: m[max(a, r.start) - r.start:min(b, r.end) - r.start] = True
        lo, hi = sorted((r.mid, r.TSS)); ce = False if E is None else bool(((E.c == r.chrom) & ((E.m1 - lo).abs() <= 5000) & ((E.m2 - hi).abs() <= 5000)).any())
        rows.append({"rank": r.rank, "read_positions": len(set(p)), "reads_in_exon": round(float(m[p - r.start].mean()), 2), "own_peak_at_promoter": bool(((P.c == r.chrom) & ((P.p - r.refseq_start).abs() <= 1000)).any()), "cicero_edge": ce})
D = D.merge(pd.DataFrame(rows), on="rank"); D["fold_change"] = 2 ** D.log2FC; D["any_edge"] = D.same_TF_edge | D.cicero_edge; D.to_csv(f"{O}/candidates_checked.tsv", sep="\t", index=False)
k1 = D.ATAC_peak; k2 = k1 & (D.reads_in_exon < .5); k3 = k2 & (D.q < .1); k4 = k3 & (D.distance <= 1e6); print("candidates", len(D), "| in ATAC", k1.sum(), "| not exonic", k2.sum(), "| FDR < 10 %", k3.sum(), "| within 1 Mb", k4.sum(), D.TF[k4].value_counts().to_dict())
S = D[k4].copy(); S["o"] = ~S.any_edge; S["az"] = -S.z.abs(); S = S.sort_values(["o", "az"]).drop(columns=["o", "az"]); S["pick"] = range(1, len(S) + 1); S.to_csv(f"{O}/selected.tsv", sep="\t", index=False)
c = ["pick", "TF", "gene", "chrom", "mid", "TSS", "distance", "state", "share", "own_reads", "read_positions", "over_others", "rank_of_79", "reads_in_exon", "own_peak_at_promoter", "same_TF_edge", "edge_on_loop", "cicero_edge", "direct_loop", "fold_change", "z", "q", "knockdowns_moving_gene", "knockdowns_tested"]
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 60); print(S[c].round(3).to_string(index=False)); X_ = D[D.any_edge]; print("all candidates with an edge"); print(X_[[x for x in c if x != "pick"] + ["ATAC_peak"]].round(3).to_string(index=False)); S[c].round(3).to_excel(f"{O}/enhancer_gene_examples.xlsx", index=False); print("done")
