# m84 (SPEC.md, "Added: the same genes in control cells"): knockdown CV over control CV, linked genes against tested genes that the list does not link. usage: now | contact. Writes nothing.
UL_T = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_contact_rules_boxes.py").read(); exec(UL_T[:UL_T.index("tl = list(TF); ALL")]); UL_I = [list(TF).index(t) for t in o19]
for n, k in (("ChIP-seq", "chip"), ("Raw q 0.05", "own"), ("Imputed q 0.05", "impq")):
    L = P[f"{k}P2|P"] & OK; r = []
    for i in UL_I:
        a, b = np.flatnonzero(L[i]), np.flatnonzero(OK[i] & ~L[i] & np.isfinite(F[i]) & np.isfinite(FK[:20, i]).all(0))
        if len(a) < 5 or len(b) < 5: continue
        q = [(cv(F[i, g]), [cv(FK[d, i, g]) for d in range(20)]) for g in (a, b)]; r.append((TF[i], len(a), len(b), *[v for c, z in q for v in (c, np.median(z), c / np.median(z), c > max(z))]))
    r = pd.DataFrame(r, columns="TF linked not_linked CV control ratio above nCV ncontrol nratio nabove".split()); print(f"@@UL {n} | TFs {len(r)} | linked: median knockdown over control {r.ratio.median():.3f}, above all 20 draws {r.above.sum()} | not linked: {r.nratio.median():.3f}, above {r.nabove.sum()} | linked ratio higher in {(r.ratio > r.nratio).sum()} TFs, median difference {(r.ratio - r.nratio).median():.3f}"); print(r.round(3).to_csv(sep="|", index=False))
print("done")
