# m67 Amendment 5: Stage 1 links against the benchmark by control-expression decile.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; O = f"{R}/m67_fc_cutoff_distribution/out"; NT = len(TFS); L = CUR & OK
Zr = np.nan_to_num(Z); Zr[~OK] = 0
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C
LC = centre(LFC); ZF = np.load(f"{O}/noise_z.npz")["z_full"].astype(float); NF = np.load(f"{O}/noise_draws.npz")["noise_lfc"].astype(float); NFC = [centre(NF[r]) for r in range(len(NF))]
NC_ = {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); b = np.full(NGn, np.nan); b[mc] = FU["ntc_cp10k"][k][ci]; NC_.setdefault(t, []).append(b)
NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); dec = np.full(LFC.shape, -1)
for i in range(NT):
    ok = np.flatnonzero(OK[i]); dec[i, ok] = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values
BEN = {"|z| >= 2": (OK & (np.abs(Zr) >= 2), [OK & (np.abs(z) >= 2) for z in ZF]), "|z| >= 3": (OK & (np.abs(Zr) >= 3), [OK & (np.abs(z) >= 3) for z in ZF]),
       "centred FC 1.25x": (OK & (np.abs(LC) >= np.log2(1.25)), [OK & (np.abs(f) >= np.log2(1.25)) for f in NFC])}
GR = [(f"decile {d + 1}", dec == d) for d in range(10)] + [("deciles 8-10", dec >= 7), ("deciles 9-10", dec >= 8), ("all", OK)]
rows = []
for bn, (T, CH) in BEN.items():
    for gn, g in GR:
        m = OK & g; npair = int(m.sum()); nl = int((L & m).sum())
        for src, TT in (("real targets", [T]), ("chance calls (control cells, mean of 10)", CH)):
            nt = np.mean([(t & m).sum() for t in TT]); ib = np.mean([(t & m & L).sum() for t in TT]); br = 100 * nt / npair; sl = 100 * nl / npair; pr = 100 * ib / max(nl, 1); rc = 100 * ib / max(nt, 1)
            rows.append({"benchmark": bn, "group": gn, "calls": src, "pairs": npair, "targets": nt, "base rate %": br, "linked pairs": nl, "share linked %": sl, "share of all Stage 1 links in group %": 100 * nl / int(L.sum()),
                         "in both": ib, "precision %": pr, "recall %": rc, "precision / base rate": pr / br if br else np.nan, "recall / share linked": rc / sl if sl else np.nan})
D = pd.DataFrame(rows)
T = BEN["|z| >= 2"][0]; m9 = OK & (dec >= 8); pt = []
for i in range(NT):
    mi = m9[i]; nl = (L[i] & mi).sum(); nt = (T[i] & mi).sum()
    if nl > 0 and nt >= 10: pt.append({"TF": TFS[i], "targets": int(nt), "linked": int(nl), "in both": int((L[i] & T[i] & mi).sum()), "recall / share linked": ((L[i] & T[i] & mi).sum() / nt) / (nl / mi.sum())})
PT = pd.DataFrame(pt)
print("deciles 9-10, |z| >= 2, per TF: TFs", len(PT), "median ratio", round(PT["recall / share linked"].median(), 3), "TFs above 1", int((PT["recall / share linked"] > 1).sum()), flush=True)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); print(D.round(3).to_string(index=False)); print(PT.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None); S["Stage1_by_expression_decile"] = D; S["Stage1_dec9_10_per_TF_z2"] = PT
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, sheet_name=k[:31], index=False)
print("done", flush=True)
