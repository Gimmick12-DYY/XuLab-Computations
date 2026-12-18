# m84 (SPEC.md, "Added: do the distal ChIP-seq links carry signal"): genes of the baseline lists whose nearest linking peak is beyond 20 kb, by peak strength and link strength; and 100 kb lists with a stricter rule for the distal links only.
import sys; sys.argv = ["x", "none"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sweep.py").read(); exec(s_[:s_.index('if WH == "one":')]); half("all"); nG_ = len(GEN); LB = {i: links(i, 1e5, 1, 0, .02) & OK0[i][LK[i]["g"]] for i in IX}
DW = np.concatenate([LK[i]["w"][LB[i] & (LK[i]["d"] > 20000)] for i in IX]); QD = {p: float(np.percentile(DW, p)) for p in (50, 75, 90)}; SD = 20301000
def mk(f): M = np.zeros(OK0.shape, bool); [M.__setitem__((i, LK[i]["g"][f(i)]), True) for i in IX]; return M & OK0
def show(nm, M, z=2.5):
    global SD; SD += 50; o = []
    for h in (("all",) if z != 2.5 else ("all", "odd", "even")): half(h); H, S, n = draws(M & OK, ID, TG[z] & OK, SD); s = S.sum(0); o.append(f"{H.sum() / s.mean():.2f} ({H.sum() / np.percentile(s, 97.5):.2f} to {H.sum() / max(np.percentile(s, 2.5), .5):.2f})") if h != "all" else o.append(f"TFs {(n > 0).sum()} median {np.median(n[n > 0]):.0f} genes {n.sum()} hits {H.sum()} precision {100 * H.sum() / n.sum():.2f} ({100 * s.mean() / n.sum():.2f}) recall {100 * H.sum() / (TG[z] & OK)[ID].sum():.1f} ({100 * s.mean() / (TG[z] & OK)[ID].sum():.1f}) ratio {H.sum() / s.mean():.2f} ({H.sum() / np.percentile(s, 97.5):.2f} to {H.sum() / max(np.percentile(s, 2.5), .5):.2f})")
    half("all"); print(f"{nm} | z {z} | {o[0]}" + (f" | odd {o[1]} | even {o[2]}" if len(o) > 1 else "")); return M
print("distal links", len(DW), "of", sum(v.sum() for v in LB.values()), "strength percentiles", QD)
for z in (2.5, 4):
    near = show("genes with a linking peak within 20 kb", mk(lambda i: LB[i] & (LK[i]["d"] <= 20000)), z); far = lambda lo, hi, f: mk(lambda i: LB[i] & (LK[i]["d"] > lo) & (LK[i]["d"] <= hi) & f(i)) & ~near
    for a, b in ((20000, 50000), (50000, 100000), (20000, 100000)): show(f"genes linked only from {a // 1000} to {b // 1000} kb", far(a, b, lambda i: True) & ~(far(20000, a, lambda i: True) if a > 20000 else np.zeros(OK0.shape, bool)), z)
    for t in (.5, .25, .1): show(f"only beyond 20 kb, peak in the top {100 * t:g} %", far(20000, 1e5, lambda i: RK[i][LK[i]["e"]] < t), z)
    for p in QD: show(f"only beyond 20 kb, distal link strength above percentile {p}", far(20000, 1e5, lambda i: LK[i]["w"] >= QD[p]), z)
for t in (.5, .25, .1):
    for n in (1, .5):
        if t <= n: show(f"100 kb list: within 20 kb peaks top {100 * n:g} %, beyond 20 kb peaks top {100 * t:g} %", mk(lambda i: LB[i] & (RK[i][LK[i]["e"]] < np.where(LK[i]["d"] <= 20000, n, t))))
print("done")
