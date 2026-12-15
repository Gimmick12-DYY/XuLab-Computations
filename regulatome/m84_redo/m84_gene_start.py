# m84 (SPEC.md, "Gene start against the main transcript"): the single gene start of the ABC gene list against the MANE Select (else Ensembl canonical) start, GENCODE 50; and whether genes that differ behave differently in the own-binding lists.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps"); import re, numpy as np, pandas as pd, os
R = "/work/users/d/y/dyy12/XuLab/regulatome"; GTF = "/vast/som/xujie_lab/Ref/hg38/gencode.v50.primary_assembly.annotation.gtf"; O = f"{R}/m84_redo/out/gene_start"; os.makedirs(O, exist_ok=True)
G = pd.read_csv(f"{R}/m2c_abc_canonical/results/HEK293T_hicfixed/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss", "strand", "Ensembl_ID"]); print("rows", len(G), "names", G.name.nunique()); G["id"] = G.Ensembl_ID.str.split(".").str[0]
W = []
for l in open(GTF):
    if l[0] == "#": continue
    c = l.split("\t", 8)
    if c[2] != "transcript": continue
    m, k = '"MANE_Select"' in c[8], '"Ensembl_canonical"' in c[8]
    if m or k: W.append((re.search(r'gene_id "([^".]+)', c[8])[1], c[8].find("_PAR_Y") >= 0, c[0], int(c[3]) - 1 if c[6] == "+" else int(c[4]), c[6], m))
W = pd.DataFrame(W, columns=["id", "par", "chr", "main", "strand", "mane"]); W = W[~W.par].sort_values("mane", ascending=False, kind="stable").drop_duplicates("id"); G = G.merge(W[["id", "chr", "main", "strand", "mane"]].rename(columns={"chr": "chr50", "strand": "strand50"}), "left", "id"); ok = G.main.notna() & (G.chr == G.chr50) & (G.strand == G.strand50); print("without a match in GENCODE 50", int((~ok).sum())); G["source"] = np.where(~ok, "none", np.where(G.mane == True, "MANE Select", "Ensembl canonical"))
G["downstream_bp"] = np.where(ok, (G.tss - G.main) * np.where(G.strand == "+", 1, -1), np.nan); G["difference_bp"] = G.downstream_bp.abs()  # negative: ours lies upstream
M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); g = M8["genes"].astype(str); OK = M8["OK"]; T = OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2.5); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); f = lambda n: (lambda k: (k > 0) & (k <= 1000))(np.where(OK, K[n], 0)); L = f("Own binding"); s69 = f("Current ABC").any(1); u = G.drop_duplicates("name", keep="last").set_index("name").reindex(g); tested = OK.any(0); d = u.difference_bp.values; sg = u.downstream_bp.values; print("tested genes", tested.sum(), "69 TFs", s69.sum())
rows = []
for n, D, S, src in (("all genes in the ABC list", G.difference_bp.values, G.downstream_bp.values, G.source.values), ("tested genes", d[tested], sg[tested], u.source.values[tested])):
    for sn, m in (("MANE Select + canonical", np.isfinite(D)), ("MANE Select", src == "MANE Select"), ("Ensembl canonical, no MANE Select", src == "Ensembl canonical")):
        r = dict(genes=n, main_transcript=sn, n=int(m.sum())); 
        for c in (500, 1000, 5000, 20000): x = m & (D > c); r.update({f"over_{c}": int(x.sum()), f"over_{c}_pct": 100 * x.sum() / max(m.sum(), 1), f"over_{c}_upstream": int((x & (S < 0)).sum()), f"over_{c}_downstream": int((x & (S > 0)).sum())})
        rows.append(r)
A = pd.DataFrame(rows); print("@@START"); print(A.round(2).to_csv(sep="|", index=False)); l, t, o = L[s69], T[s69], OK[s69]; far, near, mid = d > 1000, d <= 500, (d > 500) & (d <= 1000); B = []
print("@@LISTS pairs", int(l.sum()), "with a gene over 1 kb off", int(l[:, far].sum()), round(100 * l[:, far].sum() / l.sum(), 2), "% | tested pairs", int(o.sum()), "over 1 kb", int(o[:, far].sum()), round(100 * o[:, far].sum() / o.sum(), 2), "%")
for n, m in (("over 1 kb off", far), ("within 500 bp", near), ("500 bp to 1 kb", mid), ("no main transcript", ~np.isfinite(d)), ("all tested", tested)): h = int((l & t)[:, m].sum()); B.append(dict(genes=n, n_genes=int((m & tested).sum()), tested_pairs=int(o[:, m].sum()), target_pairs=int(t[:, m].sum()), listed_pairs=int(l[:, m].sum()), hits=h, recall_pct=100 * h / max(t[:, m].sum(), 1), precision_pct=100 * h / max(l[:, m].sum(), 1), listed_pct=100 * l[:, m].sum() / max(o[:, m].sum(), 1), target_pct=100 * t[:, m].sum() / max(o[:, m].sum(), 1)))
B = pd.DataFrame(B); print("@@PERTURB"); print(B.round(2).to_csv(sep="|", index=False)); print(u.loc[["MADCAM1", "BSG", "STK11", "CIRBP"] if {"MADCAM1", "BSG", "STK11", "CIRBP"} <= set(g) else list(g[:2]), ["tss", "main", "downstream_bp", "source"]])
with pd.ExcelWriter(f"{O}/gene_start_vs_mane.xlsx", engine="openpyxl") as w: A.round(3).to_excel(w, sheet_name="difference", index=False); B.round(3).to_excel(w, sheet_name="own_binding_lists", index=False); G.assign(tested=G.name.isin(g[tested]))[["name", "Ensembl_ID", "chr", "strand", "tss", "main", "source", "downstream_bp", "difference_bp", "tested"]].sort_values("difference_bp", ascending=False).to_excel(w, sheet_name="genes", index=False)
print("done")
