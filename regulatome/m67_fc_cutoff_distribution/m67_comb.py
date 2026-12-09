# m67 Amendment 4: combined fold change AND |z| rules; noise by control-expression decile.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; O = f"{R}/m67_fc_cutoff_distribution/out"; NT = len(TFS); L = CUR & OK; NL_ = int(L.sum()); NP_ = int(OK.sum())
Zr = np.nan_to_num(Z); Zr[~OK] = 0
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C
LC = centre(LFC)
NZ = np.load(f"{O}/noise_z.npz"); ZF = NZ["z_full"].astype(float); ZH = NZ["z_halves"].astype(float)
NF = np.load(f"{O}/noise_draws.npz")["noise_lfc"].astype(float); NFC = [centre(NF[r]) for r in range(len(NF))]
NH = np.load(f"{O}/noise_halfpairs.npz")["lfc"].astype(float); NHC = [(centre(NH[r, 0]), centre(NH[r, 1])) for r in range(len(NH))]
H = np.load(f"{R}/m66_abc_diagnosis_fc50/out/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(np.asarray(UG)).values.astype(int)
grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
NS = H["z_a"].shape[1]; comb = lambda X, s_: np.vstack([X[grp[t], s_][:, gx].mean(0) for t in TFS])
KH = [((centre(comb(H["lfc_a"], s_)), comb(H["z_a"], s_)), (centre(comb(H["lfc_b"], s_)), comb(H["z_b"], s_))) for s_ in range(NS)]
CH = [((NHC[r][0], ZH[r, 0]), (NHC[r][1], ZH[r, 1])) for r in range(len(NHC))]
FULLN = [(NFC[r], ZF[r]) for r in range(len(NFC))]; nok = OK.sum(1)
RULES = {"centred FC 1.25x AND |z| >= 2": (np.log2(1.25), 2.0), "centred FC 1.5x AND |z| >= 2": (np.log2(1.5), 2.0), "|z| >= 2 alone": (0.0, 2.0), "centred FC 1.25x alone": (np.log2(1.25), 0.0)}
def call(fc, z, lc, zc):
    up = OK & (fc >= lc) & (np.abs(z) >= zc) if lc > 0 else OK & (z >= zc); dn = OK & (fc <= -lc) & (np.abs(z) >= zc) if lc > 0 else OK & (z <= -zc)
    return up, dn
def repeat(pairs, lc, zc):
    rep, ex = [], []
    for (fa, za), (fb, zb) in pairs:
        A_ = np.logical_or(*call(fa, za, lc, zc)); B_ = np.logical_or(*call(fb, zb, lc, zc)); na, nb = A_.sum(1), B_.sum(1)
        rep.append(100 * (A_ & B_).sum() / max(na.sum(), 1)); ex.append(100 * (na * nb / nok).sum() / max(na.sum(), 1))
    return np.mean(rep), np.mean(ex), np.mean(rep) / np.mean(ex)
rows = []
for nm, (lc, zc) in RULES.items():
    up, dn = call(LC, Zr, lc, zc); T = up | dn; n_ = T.sum(1); ib = int((L & T).sum())
    ct = np.array([np.logical_or(*call(f, z, lc, zc)).sum() for f, z in FULLN]); kr, ke, kq = repeat(KH, lc, zc); _, _, nq = repeat(CH, lc, zc)
    sgn = int((T & (np.sign(LC) != np.sign(Zr))).sum())
    rows.append({"rule": nm, "targets": int(T.sum()), "share of pairs %": 100 * T.sum() / NP_, "per TF median up": float(np.median(up.sum(1))), "per TF median down": float(np.median(dn.sum(1))), "per TF median either": float(np.median(n_)),
                 "TFs >= 50": int((n_ >= 50).sum()), "chance total (mean of 10)": float(ct.mean()), "chance range": f"{ct.min()}-{ct.max()}", "real / chance": T.sum() / ct.mean(),
                 "knockdown halves repeat %": kr, "knockdown halves expected %": ke, "knockdown halves ratio": kq, "control halves ratio": nq,
                 "Stage 1 in both": ib, "precision %": 100 * ib / NL_, "recall %": 100 * ib / max(T.sum(), 1), "base rate (targets share of pairs) %": 100 * T.sum() / NP_, "targets where FC and z signs differ": sgn})
CR = pd.DataFrame(rows)
# expression deciles: per TF control mean CP10k (lane-matched reference, mean over units)
NC_ = {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); b = np.full(NGn, np.nan); b[mc] = FU["ntc_cp10k"][k][ci]; NC_.setdefault(t, []).append(b)
NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); dec = np.full(LFC.shape, -1)
for i in range(NT):
    ok = np.flatnonzero(OK[i]); dec[i, ok] = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values
fc1 = lambda f: np.abs(f) >= np.log2(1.25); z2 = lambda z: np.abs(z) >= 2
E = []
for d in range(10):
    m = OK & (dec == d)
    E.append({"control-expression decile": d + 1, "median control CP10k": float(np.median(NC[m])), "pairs": int(m.sum()),
              "knockdown: share passing centred 1.25x %": 100 * fc1(LC[m]).mean(), "chance: share passing centred 1.25x %": 100 * np.mean([fc1(f[m]).mean() for f in NFC]),
              "knockdown: share passing |z| >= 2 %": 100 * z2(Zr[m]).mean(), "chance: share passing |z| >= 2 %": 100 * np.mean([z2(z[m]).mean() for z in ZF]),
              "knockdown: share passing both %": 100 * (fc1(LC[m]) & z2(Zr[m])).mean(), "chance: share passing both %": 100 * np.mean([(fc1(f[m]) & z2(z[m])).mean() for f, z in FULLN])})
E = pd.DataFrame(E); E["centred 1.25x: real / chance"] = E["knockdown: share passing centred 1.25x %"] / E["chance: share passing centred 1.25x %"]; E["|z| >= 2: real / chance"] = E["knockdown: share passing |z| >= 2 %"] / E["chance: share passing |z| >= 2 %"]
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); print(CR.round(3).to_string(index=False)); print(E.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None); S["Combined_rules"] = CR; S["By_expression_decile"] = E
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, sheet_name=k, index=False)
print("done", flush=True)
