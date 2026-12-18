# m84 (SPEC.md, "Added: ChIP-seq cutoff sweep"), check: which pairs make the hits at |z| of 4 and 5, is the knocked-down gene itself among the targets, and does one TF carry the ratio.
import sys; W_ = sys.argv; sys.argv = ["x", "none"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sweep.py").read(); exec(s_[:s_.index('if WH == "one":')]); half("all"); M = lists(BASE)
ALI = {"HP1": ["CBX5", "CBX1", "CBX3"]}; print("own gene tested:", {TF[i]: [bool(OK0[i, GEN == g].any()) for g in ALI.get(TF[i], [TF[i]])] for i in IX})
pos = {}; CHR = Z["chrom"]
for z in (4, 5): print("@@ |z| >=", z, "targets per TF", {TF[i]: (int(TG[z][i].sum()), int((TG[z] & M)[i].sum())) for i in IX if TG[z][i].any()})
for z in (2.5, 3, 4, 5):
    H, S, n = draws(M, ID, TG[z], 20299900); r = {TF[i]: round((H.sum() - H[j]) / (S.mean(1).sum() - S.mean(1)[j]), 3) for j, i in enumerate(IX)}; w = min(r, key=r.get); print(f"ratio at {z}:", round(H.sum() / S.mean(1).sum(), 3), "| lowest when one TF is left out:", r[w], "without", w, "| without CTCF:", r["CTCF"], "| without ZNF143:", r["ZNF143"])
for k, nm in (((100000, 1, 90, .02), "strength above 90th"), ((100000, .1, 0, .02), "top 10 % peaks"), ((2000, 1, 0, .02), "2 kb"), ((100000, 1, 0, .02), "baseline")):
    L = lists(k); H, S, n = draws(L, ID, TG[2.5], 20299950); s = S.mean(1); a = [TF[i] for i in IX]; ne = [j for j, t in enumerate(a) if t not in ("ZNF143",)]; hi = np.percentile(S[ne].sum(0), 97.5); print(f"{nm}: all {H.sum() / s.sum():.3f} | without ZNF143 {H[ne].sum() / s[ne].sum():.3f}, low {H[ne].sum() / hi:.3f} | ZNF143 {H[a.index('ZNF143')]} hits of {n[a.index('ZNF143')]}, random {s[a.index('ZNF143')]:.0f}")
print("done")
