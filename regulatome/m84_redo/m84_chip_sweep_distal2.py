# m84 (SPEC.md, "Added: near and distal links of four 100 kb settings"): share of distal links and pairs, and the knockdown hits of near and distal-only pairs.
import sys; sys.argv = ["x", "none"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sweep.py").read(); exec(s_[:s_.index('if WH == "one":')]); half("all"); ng = len(GEN); rows = []
for j, (nm, t, f) in enumerate((("a all peaks", 1, 0), ("b top 50 %", .5, 0), ("c strength above 50th", 1, 50), ("d top 50 %, strength above 50th", .5, 50))):
    k = (100000, t, f, .02); M = lists(k); D = np.full(OK0.shape, np.inf); dl = []
    for i in IX: m = links(i, 1e5, t, FL[f], .02) & OK0[i][LK[i]["g"]]; np.minimum.at(D[i], LK[i]["g"][m], LK[i]["d"][m]); dl.append(LK[i]["d"][m])
    assert (np.isfinite(D) == M).all(); dl = np.concatenate(dl); n = M.sum(); print(f"@@D1 {nm} | pairs {n} | nearest link over 20 kb {100 * (M & (D > 20000)).sum() / n:.1f} % | over 50 kb {100 * (M & (D > 50000)).sum() / n:.1f} % | links {len(dl)} | over 20 kb {100 * (dl > 20000).mean():.1f} % | over 50 kb {100 * (dl > 50000).mean():.1f} %")
    for q, (gn, X) in enumerate((("all", M), ("within 20 kb", M & (D <= 20000)), ("only beyond 20 kb", M & (D > 20000)))):
        H, S, w = draws(X, ID, TG[2.5], 20302000 + 100 * j + 30 * q); s = S.sum(0); h, G, K = H.sum(), w.sum(), TG[2.5][ID].sum(); print(f"@@D2 {nm} | {gn} | TFs {(w > 0).sum()} | pairs {G} | hits {h} | precision {100 * h / G:.2f} random {100 * s.mean() / G:.2f} | ratio {h / s.mean():.2f} ({h / np.percentile(s, 97.5):.2f} to {h / np.percentile(s, 2.5):.2f}) | recall {100 * h / K:.1f} random {100 * s.mean() / K:.1f}")
print("done")
