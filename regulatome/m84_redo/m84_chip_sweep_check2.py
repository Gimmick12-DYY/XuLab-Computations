# m84 (SPEC.md, "Added: ChIP-seq cutoff sweep"), check: does one TF carry the gain of 20 kb and the strongest half of the peaks, per |z| rule.
import sys; sys.argv = ["x", "none"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sweep.py").read(); exec(s_[:s_.index('if WH == "one":')]); half("all"); a = [TF[i] for i in IX]
for nm, k in (("baseline", BASE), ("20 kb, all peaks", (20000, 1, 0, .02)), ("20 kb, top 50 %", (20000, .5, 0, .02)), ("20 kb, top 10 %", (20000, .1, 0, .02))):
    M = lists(k); print("##", nm)
    for z in (2.5, 3, 4, 5):
        H, S, n = draws(M, ID, TG[z], 20299960); o = []
        for ex_ in ((), ("ZNF143",), ("CTCF",), ("ZNF143", "CTCF")): j = [q for q, t in enumerate(a) if t not in ex_]; s = S[j].sum(0); o.append(f"{'without ' + ' and '.join(ex_) if ex_ else 'all 19'}: {H[j].sum()} hits, {H[j].sum() / s.mean():.2f} ({H[j].sum() / np.percentile(s, 97.5):.2f} to {H[j].sum() / max(np.percentile(s, 2.5), .5):.2f})")
        e = S.mean(1); print(z, "|", " | ".join(o), "| TFs with 3 or more hits expected, above random:", int(((H > e) & (e >= 3)).sum()), "of", int((e >= 3).sum()))
    if nm == "20 kb, top 50 %": H, S, n = draws(M, ID, TG[2.5], 20299960); e = S.mean(1); print("per TF 2.5: " + "; ".join(f"{t} {n[q]} genes {H[q]}/{e[q]:.1f}" for q, t in enumerate(a)))
print("done")
