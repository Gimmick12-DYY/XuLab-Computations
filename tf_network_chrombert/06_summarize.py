"""Post-hoc summaries: shift ranked by observed/null ratio; EZH2 module by lift.

EZH2 lift: for TF X, lift_s = P(X+ | EZH2+, state s) / P(X+ | state s) over
co-bound bins, s in {Polycomb (ReprPC, ReprPCWk, EnhBiv, TssBiv), other known}.
log2(lift_PcG / lift_other) > 0 = classical (PcG) partner, < 0 = non-classical.
Significance: Woolf test that the EZH2-X odds ratio differs between the two
state classes (= the EZH2 x PcG interaction of a logistic model), BH.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfnet_common import *  # noqa

out = f"{OUT}/B_context"
rep = {}
for f in sorted(glob.glob(f"{out}/*_shift.tsv")):
    g = os.path.basename(f).replace("_shift.tsv", "")
    d = pd.read_csv(f, sep="\t")
    d["shift_over_null"] = d["shift"] / d["null_mean_shift"]
    d.to_csv(f, sep="\t", index=False, float_format="%.4g")
    ok = d[(d.q_BH <= 0.05) & (d.n_pos_bins_in_group >= 30)]
    rep[g] = dict(n_bins=int(d.n_bins_group.iloc[0]), n_q05=int((d.q_BH <= 0.05).sum()),
                  top_by_ratio=ok.nlargest(8, "shift_over_null")[["TF", "shift", "null_mean_shift", "shift_over_null", "q_BH"]].round(4).values.tolist())

bins, status, tfs = load_status()
cob = bins.npos.to_numpy() >= 3
b = bins[cob]; S = status[cob] >= 3
known = (b.chromhmm != "NA").to_numpy()
b = b[known]; S = S[known]
pc = b.chromhmm.isin(POLYCOMB_STATES).to_numpy()
e = tfs.index("EZH2"); ez = S[:, e]
rows = []
for j, tf in enumerate(tfs):
    if j == e:
        continue
    x = S[:, j]
    lp = x[ez & pc].mean() / x[pc].mean()
    lo = x[ez & ~pc].mean() / x[~pc].mean()
    lor, var = [], []
    for m in (pc, ~pc):
        t = np.array([[(x & ez & m).sum(), (~x & ez & m).sum()],
                      [(x & ~ez & m).sum(), (~x & ~ez & m).sum()]], dtype=float) + 0.5
        lor.append(np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]))); var.append((1 / t).sum())
    coef = lor[0] - lor[1]
    pv = 2 * norm.sf(abs(coef) / np.sqrt(sum(var)))
    rows.append(dict(TF=tf, frac_pos_EZH2pos_PcG=x[ez & pc].mean(), frac_pos_PcG=x[pc].mean(),
                     frac_pos_EZH2pos_other=x[ez & ~pc].mean(), frac_pos_other=x[~pc].mean(),
                     lift_PcG=lp, lift_other=lo, log2_lift_ratio=np.log2(lp / lo),
                     interaction_logOR=coef, p=pv))
d = pd.DataFrame(rows); d["q_BH"] = bh(d.p.values)
d = d.sort_values("log2_lift_ratio", ascending=False)
d.to_csv(f"{out}/EZH2_module_lift.tsv", sep="\t", index=False, float_format="%.4g")
s = d[d.q_BH <= 0.05]
cols = ["TF", "lift_PcG", "lift_other", "log2_lift_ratio", "q_BH"]
rep["EZH2"] = dict(n_cobound_PcG=int(pc.sum()), n_cobound_other=int((~pc).sum()),
                   n_EZH2pos_PcG=int((ez & pc).sum()), n_EZH2pos_other=int((ez & ~pc).sum()),
                   classical=s[s.log2_lift_ratio > 0].head(15)[cols].round(3).values.tolist(),
                   nonclassical=s[s.log2_lift_ratio < 0].sort_values("log2_lift_ratio").head(15)[cols].round(3).values.tolist(),
                   n_classical_q05=int((s.log2_lift_ratio > 0).sum()), n_nonclassical_q05=int((s.log2_lift_ratio < 0).sum()))
json.dump(rep, open(f"{out}/B_summary.json", "w"), indent=1, default=float)
print(json.dumps(rep, indent=0, default=float))
