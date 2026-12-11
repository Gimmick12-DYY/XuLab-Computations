import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
B = "/work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq"; s = open(f"{B}/examples_fc.py").read(); exec(s[:s.index("out = []")])
c = np.log2(1.2); R = []
for hub, g, ts in rows:
    if g not in gi: continue
    for t in TFS:
        l = fc(t, g)[0]
        if np.isfinite(Z[ti[t], gi[g]]) and np.isfinite(l): R.append((hub, g, t, t in ts, l))
D = pd.DataFrame(R, columns=["hub", "gene", "tf", "hub_tf", "l"]); D["hit"] = D.l.abs() >= c
for nm, d in (("all", D), ("no RPS15", D[D.gene != "RPS15"])):
    a = d[d.hub_tf]; b = d[~d.hub_tf]
    print(nm, f"hub TFs {a.hit.sum()}/{len(a)} ({100*a.hit.mean():.0f}%) | other TFs {b.hit.sum()}/{len(b)} ({100*b.hit.mean():.0f}%)")
for hub in D.hub.unique():
    a = D[(D.hub == hub) & D.hub_tf]; b = D[(D.hub == hub) & ~D.hub_tf]
    print(hub, f"hub {a.hit.sum()}/{len(a)} ({100*a.hit.mean():.0f}%) other {b.hit.sum()}/{len(b)} ({100*b.hit.mean():.0f}%)")
h = D[D.hub_tf & D.hit]; print("; ".join(f"{g}<-{t} {l:+.2f}" for g, t, l in zip(h.gene, h.tf, h.l)))
