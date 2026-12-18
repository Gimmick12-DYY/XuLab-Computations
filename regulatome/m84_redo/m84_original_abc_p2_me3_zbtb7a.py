# m84 (SPEC.md, "Added: ZBTB7A with H3K27me3"): the same as m84_original_abc_p2_me3.py and its table for ZBTB7A alone. usage: build | table
import sys; B_ = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; WHAT_ = sys.argv[1]; assert WHAT_ in ("build", "table")
def sub(s, *ab):
    for a, b, n in ab: assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
    return s
if WHAT_ == "build":
    exec(sub(open(f"{B_}/m84_original_abc_p2_me3.py").read(), ('REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]', 'REP = ["ZBTB7A"]', 1), ("P2_repressors_H3K27me3", "P2_ZBTB7A_H3K27me3", 2)))
else:
    exec(sub(open(f"{B_}/m84_original_abc_p2_me3_table.py").read(), ("P2_repressors_H3K27me3", "P2_ZBTB7A_H3K27me3", 2), ("/repressors_H3K27ac", "/ZBTB7A_H3K27ac", 2), ('"ChIP-seq exists for EZH2, PCGF6, SETDB1 and HP1 only."', '"ZBTB7A"', 0)).replace("seed = 20296000", "seed = 20297000"))
    C3 = CN; sys.argv = ["x"]; sb = open(f"{B_}/m84_original_abc_p2_boxes_with_controls.py").read(); exec(sb[:sb.index("tl = list(TF); ALL")]); i = list(TF).index("ZBTB7A"); Z = np.load(f"{OB}/lists_original_abc_P2_ZBTB7A_H3K27me3.npz", allow_pickle=True); ln = lambda v: " ".join(f"{x:.3f}" for x in (cv(v), *np.percentile(v, (5, 25, 50, 75, 95)))); N = {}; print("@@LINES whiskers 5 and 95 %")
    for s, n in (("chip", "ChIP-seq"), ("std", "raw, standard"), ("own", "raw, q 0.05"), ("impstd", "imputed, standard"), ("impq", "imputed, q 0.05")): g = np.flatnonzero(Z[f"{s}P2|me3"][i] & OK[i]); c = C3.loc[("me3", f"{s}P2", "ZBTB7A")]; N[s] = len(g); print(f"## {n}\nZBTB7A", f"{len(g)} {int(c.peaks)} {int(c.peaks_with_a_link)} {ln(F[i, g])}" if len(g) else "NONE")
    for s, n in (("std", "standard"), ("own", "q 0.05")): k = N[s] or N["chip"]; print(f"## random genes, {n} file\nZBTB7A {k} - - {ln(FK[0, i, RG[0, i][:k]])}")
    print("@@END")
