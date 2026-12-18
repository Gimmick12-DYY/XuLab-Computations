# m84 (SPEC.md, "Added: fewer genes per peak"): how many genes a ChIP-seq peak links and how many TFs a gene has; lists where a peak links only its 1, 2 or 3 strongest genes, 100 kb.
import sys; sys.argv = ["x", "none"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sweep.py").read(); exec(s_[:s_.index('if WH == "one":')]); half("all"); SD = 20303000
def rank(i, m):  # place of the gene among the genes that the peak links, by link strength, ties to the nearer gene
    o = LK[i]; ix = np.flatnonzero(m); s = ix[np.lexsort((o["d"][ix], -o["w"][ix], o["e"][ix]))]; e = o["e"][s]; st = np.r_[0, np.flatnonzero(e[1:] != e[:-1]) + 1]; r = np.full(len(m), 10**6); r[s] = np.arange(len(s)) - np.repeat(st, np.diff(np.r_[st, len(s)])); return r
for t in (1, .5):
    LM = {i: links(i, 1e5, t, 0, .02) & OK0[i][LK[i]["g"]] for i in IX}; RR = {i: rank(i, LM[i]) for i in IX}
    if t == 1:
        gp = np.concatenate([np.bincount(LK[i]["e"][LM[i]]) for i in IX]); gp = gp[gp > 0]; B = lists(BASE)[ID]; tg = B.sum(0)[OK0[ID].any(0)]; pg = np.concatenate([np.bincount(LK[i]["g"][LM[i]]) for i in IX]); pg = pg[pg > 0]; print(f"@@COUNT genes per linking peak: median {np.median(gp):.0f}, mean {gp.mean():.2f}, 2 or more {100 * (gp > 1).mean():.0f} %, 4 or more {100 * (gp > 3).mean():.0f} % | peaks of a TF per linked gene: median {np.median(pg):.0f}, mean {pg.mean():.2f} | of 19 TFs per tested gene: median {np.median(tg):.0f}, mean {tg.mean():.1f} | linked share of the tested pairs {100 * B.sum() / OK0[ID].sum():.1f} %")
    for n in (99, 3, 2, 1):
        L = np.zeros(OK0.shape, bool); F = np.zeros(OK0.shape, bool); nl = 0
        for i in IX: m = LM[i] & (RR[i] < n); nl += m.sum(); L[i, LK[i]["g"][m]] = True; F[i, LK[i]["g"][m & (LK[i]["d"] <= 20000)]] = True
        o = []
        for h, X, z in (("all", L, 2.5), ("odd", L, 2.5), ("even", L, 2.5), ("all", L, 4), ("all", L & ~F, 2.5)):
            SD += 30; half(h); H, S, w = draws(X & OK, ID, TG[z] & OK, SD); s = S.sum(0); q = H.sum(); rt = f"{q / s.mean():.2f} ({q / np.percentile(s, 97.5):.2f} to {q / np.percentile(s, 2.5):.2f})"
            o.append(f"TFs {(w > 0).sum()} median {np.median(w[w > 0]):.0f} pairs {w.sum()} links {nl} hits {q} precision {100 * q / w.sum():.2f} ({100 * s.mean() / w.sum():.2f}) recall {100 * q / (TG[z] & OK)[ID].sum():.1f} ({100 * s.mean() / (TG[z] & OK)[ID].sum():.1f}) ratio {rt}" if len(o) == 0 else rt)
        half("all"); print(f"@@R {'all' if t == 1 else 'top 50 %'} peaks, {'every gene' if n == 99 else f'{n} strongest gene(s)'} per peak | {o[0]} | odd {o[1]} | even {o[2]} | z4 {o[3]} | only beyond 20 kb {100 * (L & ~F).sum() / L.sum():.1f} % of pairs, {o[4]}")
print("done")
