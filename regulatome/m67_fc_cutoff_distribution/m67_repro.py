# m67 Amendment 2: chance level of split-half reproducibility (expected repeat share if halves were independent; noise-only half pairs from control cells).
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
O = f"{R}/m67_fc_cutoff_distribution/out"; NT = len(TFS)
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C
H = np.load(f"{R}/m66_abc_diagnosis_fc50/out/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(np.asarray(UG)).values.astype(int)
grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
NS = H["lfc_a"].shape[1]; comb = lambda X, s_: np.vstack([X[grp[t], s_][:, gx].mean(0) for t in TFS])
HL = [(comb(H["lfc_a"], s_), comb(H["lfc_b"], s_)) for s_ in range(NS)]; HZ = [(comb(H["z_a"], s_), comb(H["z_b"], s_)) for s_ in range(NS)]
NP_ = np.load(f"{O}/noise_halfpairs.npz"); assert (NP_["tfs"].astype(str) == np.asarray(TFS)).all(); NH = NP_["lfc"].astype(float)
nok = OK.sum(1)
def stats(pairs, rule):
    rep, exw, exm = [], [], []
    for a, b in pairs:
        A_, B_ = OK & rule(a), OK & rule(b); na, nb = A_.sum(1), B_.sum(1)
        rep.append(100 * (A_ & B_).sum() / max(na.sum(), 1)); exw.append(100 * (na * nb / nok).sum() / max(na.sum(), 1)); exm.append(100 * np.mean(np.r_[na / nok, nb / nok]))
    return np.mean(rep), np.mean(exw), np.mean(exm), np.min(rep), np.max(rep)
rules = []
for c in (1.25, 1.3, 1.4):
    for cen in (False, True):
        rules.append((f"{c}x", f"{'centred' if cen else 'raw'} either", cen, (lambda c: lambda x: np.abs(x) >= np.log2(c))(c)))
        rules.append((f"{c}x", f"{'centred' if cen else 'raw'} down", cen, (lambda c: lambda x: x <= -np.log2(c))(c)))
rules += [("literal 50 %", "raw: up >= 1.5x or down <= 0.5x", False, lambda x: (x >= np.log2(1.5)) | (x <= -1)), ("1.5x", "raw either (symmetric 50 %)", False, lambda x: np.abs(x) >= np.log2(1.5))]
rows = []
for cut, ver, cen, rule in rules:
    pr = [(centre(a), centre(b)) for a, b in HL] if cen else HL; nz = [(centre(NH[r, 0]), centre(NH[r, 1])) for r in range(NH.shape[0])] if cen else [(NH[r, 0], NH[r, 1]) for r in range(NH.shape[0])]
    rp, ew, em, lo, hi = stats(pr, rule); nrp, new, _, nlo, nhi = stats(nz, rule)
    rows.append({"cutoff": cut, "version": ver, "split-half repeat share % (knockdown halves)": rp, "range over 10 splits": f"{lo:.2f}-{hi:.2f}", "share of a half's genes called % (mean over halves and TFs)": em,
                 "expected repeat share if independent % (half-A weighted)": ew, "ratio: repeat / expected": rp / ew, "ratio: repeat / mean share": rp / em,
                 "noise-only: repeat share % (control-cell half pairs, 10 draws)": nrp, "noise-only range": f"{nlo:.2f}-{nhi:.2f}", "noise-only expected if independent %": new, "noise-only ratio": nrp / new})
rp, ew, em, lo, hi = stats(HZ, lambda x: np.abs(x) >= 2)
rows.append({"cutoff": "|z| >= 2", "version": "per half (m66 a)", "split-half repeat share % (knockdown halves)": rp, "range over 10 splits": f"{lo:.2f}-{hi:.2f}", "share of a half's genes called % (mean over halves and TFs)": em, "expected repeat share if independent % (half-A weighted)": ew, "ratio: repeat / expected": rp / ew, "ratio: repeat / mean share": rp / em})
T = pd.DataFrame(rows); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); print(T.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None); S["C_repro_chance"] = T
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, sheet_name=k, index=False)
print("done", flush=True)
