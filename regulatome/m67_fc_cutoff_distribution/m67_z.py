# m67 Amendment 3: |z| chance counts, control-halves repeat for |z|, size-matched |z| vs centred fold change.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; O = f"{R}/m67_fc_cutoff_distribution/out"; NT = len(TFS); L = CUR & OK; NL_ = int(L.sum()); NP_ = int(OK.sum())
Zr = np.nan_to_num(Z); Zr[~OK] = 0; assert int((OK & (np.abs(Zr) >= 2)).sum()) == 63954
NZ = np.load(f"{O}/noise_z.npz"); assert (NZ["tfs"].astype(str) == np.asarray(TFS)).all(); ZF = NZ["z_full"].astype(float); ZH = NZ["z_halves"].astype(float)
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C
H = np.load(f"{R}/m66_abc_diagnosis_fc50/out/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(np.asarray(UG)).values.astype(int)
grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
NS = H["z_a"].shape[1]; comb = lambda X, s_: np.vstack([X[grp[t], s_][:, gx].mean(0) for t in TFS])
KZ = [(comb(H["z_a"], s_), comb(H["z_b"], s_)) for s_ in range(NS)]; KL = [(centre(comb(H["lfc_a"], s_)), centre(comb(H["lfc_b"], s_))) for s_ in range(NS)]
NOISE = np.load(f"{O}/noise_draws.npz")["noise_lfc"].astype(float); NCF = [centre(NOISE[r]) for r in range(NOISE.shape[0])]
NH = np.load(f"{O}/noise_halfpairs.npz")["lfc"].astype(float); NHC = [(centre(NH[r, 0]), centre(NH[r, 1])) for r in range(NH.shape[0])]
ZHp = [(ZH[r, 0], ZH[r, 1]) for r in range(ZH.shape[0])]; LC = centre(LFC); nok = OK.sum(1)
def repeat(pairs, rule):
    rep, ex = [], []
    for a, b in pairs:
        A_, B_ = OK & rule(a), OK & rule(b); na, nb = A_.sum(1), B_.sum(1); rep.append(100 * (A_ & B_).sum() / max(na.sum(), 1)); ex.append(100 * (na * nb / nok).sum() / max(na.sum(), 1))
    return np.mean(rep), np.mean(ex), np.mean(rep) / np.mean(ex)
rows = []
for c in (2.0, 2.5, 3.0):
    up, dn = (OK & (Zr >= c)).sum(1), (OK & (Zr <= -c)).sum(1)
    cu = np.array([np.median((OK & (ZF[r] >= c)).sum(1)) for r in range(len(ZF))]); cd = np.array([np.median((OK & (ZF[r] <= -c)).sum(1)) for r in range(len(ZF))])
    ce = np.array([np.median((OK & (np.abs(ZF[r]) >= c)).sum(1)) for r in range(len(ZF))]); ct = np.array([(OK & (np.abs(ZF[r]) >= c)).sum() for r in range(len(ZF))])
    T = OK & (np.abs(Zr) >= c); rule = (lambda c: lambda x: np.abs(x) >= c)(c); kr, ke, kq = repeat(KZ, rule); nr, ne, nq = repeat(ZHp, rule); ib = int((L & T).sum())
    rows.append({"|z| cutoff": c, "real up per TF median": float(np.median(up)), "chance up per TF median": float(np.median(cu)), "real down per TF median": float(np.median(dn)), "chance down per TF median": float(np.median(cd)),
                 "real either per TF median": float(np.median(up + dn)), "chance either per TF median": float(np.median(ce)), "real total": int(T.sum()), "chance total (mean of 10)": float(ct.mean()), "chance total range": f"{ct.min()}-{ct.max()}",
                 "real share of pairs %": 100 * T.sum() / NP_, "chance share of pairs %": 100 * ct.mean() / NP_,
                 "knockdown halves repeat %": kr, "knockdown halves expected %": ke, "knockdown halves ratio": kq, "control halves repeat %": nr, "control halves expected %": ne, "control halves ratio": nq,
                 "Stage 1 in both": ib, "precision %": 100 * ib / NL_, "recall %": 100 * ib / max(T.sum(), 1)})
ZC = pd.DataFrame(rows)
az = np.sort(np.abs(Zr[OK]))[::-1]; zst = float(az[98222 - 1]); ac = np.sort(np.abs(LC[OK]))[::-1]; cst = float(ac[63954 - 1])
def zrow(name, c):
    T = OK & (np.abs(Zr) >= c); rule = lambda x: np.abs(x) >= c; ct = [(OK & (np.abs(ZF[r]) >= c)).sum() for r in range(len(ZF))]; kr, ke, kq = repeat(KZ, rule); nr, ne, nq = repeat(ZHp, rule); ib = int((L & T).sum())
    return {"rule": name, "cutoff": c, "targets": int(T.sum()), "per TF median": float(np.median(T.sum(1))), "chance total (mean of 10)": float(np.mean(ct)), "real / chance": T.sum() / np.mean(ct), "knockdown halves repeat %": kr, "knockdown halves expected %": ke, "knockdown halves ratio": kq,
            "control halves repeat %": nr, "control halves expected %": ne, "control halves ratio": nq, "Stage 1 in both": ib, "precision %": 100 * ib / NL_, "recall %": 100 * ib / max(T.sum(), 1), "share of pairs %": 100 * T.sum() / NP_}
def frow(name, lc):
    T = OK & (np.abs(LC) >= lc); rule = lambda x: np.abs(x) >= lc; ct = [(OK & (np.abs(NCF[r]) >= lc)).sum() for r in range(len(NCF))]; kr, ke, kq = repeat(KL, rule); nr, ne, nq = repeat(NHC, rule); ib = int((L & T).sum())
    return {"rule": name, "cutoff": 2 ** lc, "targets": int(T.sum()), "per TF median": float(np.median(T.sum(1))), "chance total (mean of 10)": float(np.mean(ct)), "real / chance": T.sum() / np.mean(ct), "knockdown halves repeat %": kr, "knockdown halves expected %": ke, "knockdown halves ratio": kq,
            "control halves repeat %": nr, "control halves expected %": ne, "control halves ratio": nq, "Stage 1 in both": ib, "precision %": 100 * ib / NL_, "recall %": 100 * ib / max(T.sum(), 1), "share of pairs %": 100 * T.sum() / NP_}
ZM = pd.DataFrame([zrow("|z| (size of centred 1.25x)", zst), frow("centred fold change 1.25x (benchmark)", np.log2(1.25)), zrow("|z| >= 2 (old benchmark)", 2.0), frow("centred fold change (size of |z| >= 2)", cst)])
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); print(ZC.round(3).to_string(index=False)); print(ZM.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None); S["Z_chance"] = ZC; S["Z_vs_FC_matched"] = ZM
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, sheet_name=k, index=False)
print("done", flush=True)
