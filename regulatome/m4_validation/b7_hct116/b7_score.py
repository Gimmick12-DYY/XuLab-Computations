# B7: frozen HEK293T lists (a)-(e) (b6_core/lists) scored against the HCT116 knockdown matrices (kd_response_v2.py on HCT116 cells), per SPEC.md.
# Effect = b3b4.py score() (mean |R| over list genes minus mean over 1,000 expression-matched random sets, / SD of the sets), seed 20261109+2.
# PRIMARY (e)-(a), (a)-(d), (e)-(d); CO-PRIMARY Fisher OR top-5% responders for (a),(e),(d); SECONDARY (b),(c), ceiling-weighted, leave-NRF1-out. No diagonal.
# load(), score(), bstat() copied from b3b4.py / b6_core.py; only paths and seed differ. Writes pooled.tsv, per_tf.tsv, reliability_ceilings.tsv.
import os, subprocess
import numpy as np, pandas as pd
from scipy import stats
X = "/work/users/d/y/dyy12/XuLab"; M4 = f"{X}/regulatome/m4_validation"; O = f"{M4}/b7_hct116"; KD = f"{O}/kd_out"; LD = f"{M4}/b6_core/lists"
assert not os.path.exists(f"{O}/manifest_b7.sha256") and not os.path.exists(f"{O}/pooled.tsv"), "B7 outputs exist; frozen"
v = subprocess.run("sha256sum regulatome/r5_core/manifest_v7.sha256 && sha256sum -c --quiet regulatome/r5_core/manifest_v7.sha256 && sha256sum -c --quiet regulatome/m4_validation/b6_core/manifest_b6.sha256", shell=True, cwd=X, capture_output=True, text=True)
assert v.returncode == 0 and v.stdout.startswith("b89b483bba64b4e54cd39ed4f116510528702e3d35ebd9b282b7fe01f45f76ac"), "manifest check failed: " + v.stdout + v.stderr
print("manifest v7 and b6 lists verified", flush=True)
SEED = 20261111; NR = 1000; NB = 10000; ARMS = {"arm1": "arm1_high_knockdown", "arm2": "arm2_all_cell"}; ALIAS = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; panel = lambda t: ALIAS.get(t, t)
LISTS = ["a_core", "b_promoter_only", "c_distal_only", "d_atac_only", "e_binding_only"]; MIN_A = 50; MIN_L = 10
LST = {}
for f in sorted(os.listdir(LD)):
    T_ = pd.read_csv(f"{LD}/{f}", sep="\t"); LST[f[:-4]] = {k: list(T_.gene[T_.list == k]) for k in LISTS}
def load(a):  # b3b4.py load(), paths only
    d = np.load(f"{KD}/{ARMS[a]}/kd_response.npz", allow_pickle=True); q = pd.read_csv(f"{KD}/{ARMS[a]}/guide_qc.tsv", sep="\t"); u = d["units"].tolist(); ui = {x: k for k, x in enumerate(u)}; uni = d["ntc_detect"] >= .1; g = d["genes"][uni]; Z = d["z"][:, uni].astype(float); kp = q[q.kept == 1]; prim = kp[kp.kind.isin(["all", "construct"])]; tfs = sorted(prim.tf.unique())
    P_ = np.vstack([np.nanmean(Z[[ui[x] for x in prim.unit[prim.tf == t]]], axis=0) for t in tfs]); P_ = np.nan_to_num(P_); gm = P_.mean(0); Rr = P_ - gm; tm = Rr.mean(1, keepdims=True); Rr = Rr - tm; rep = {}
    for t in tfs:
        h = sorted(kp.unit[(kp.tf == t) & (kp.kind == "half")]); c = sorted(kp.unit[(kp.tf == t) & (kp.kind == "construct")]); pair = h if len(h) == 2 else (c if len(c) == 2 else None); rep[t] = np.corrcoef(*[np.nan_to_num(Z[ui[x]]) - gm for x in pair])[0, 1] if pair else np.nan
    return dict(g=g, gi={x: k for k, x in enumerate(g)}, R=Rr, tfs=tfs, rep=pd.Series(rep), mean=d["ntc_mean"][uni].astype(float), nused=prim.groupby("tf").n_used.sum())
def bstat(e, w=None, rng=None):  # b3b4.py bstat(), unchanged
    e = np.asarray(e, float); n = len(e)
    if n == 0: return dict(n=0)
    w = np.ones(n) if w is None else np.asarray(w, float); mean = np.average(e, weights=w); o = dict(n=n, mean=round(mean, 3))
    if n < 2: return o
    ix = rng.integers(0, n, (NB, n)); ww = w[ix]; bs = np.where(ww.sum(1) > 0, (e[ix] * ww).sum(1) / np.maximum(ww.sum(1), 1e-12), np.nan); pos = int((e > 0).sum()); nz = int((e != 0).sum()); o.update(ci_lo=round(np.nanpercentile(bs, 2.5), 3), ci_hi=round(np.nanpercentile(bs, 97.5), 3), n_pos=pos, sign_p=float(f"{stats.binomtest(pos, nz, .5).pvalue:.3g}")); return o
PER, CEIL = [], []
for a in ARMS:
    D = load(a); rng = np.random.default_rng(SEED + (a == "arm2")); g, gi, Rr, tfs = D["g"], D["gi"], D["R"], D["tfs"]; pts = sorted({panel(t) for t in tfs}); Rp = np.vstack([Rr[[i for i, t in enumerate(tfs) if panel(t) == p]].mean(0) for p in pts]); Ap = np.abs(Rp); pi = {p: k for k, p in enumerate(pts)}
    bins = pd.qcut(D["mean"], 20, labels=False, duplicates="drop"); BG = [np.flatnonzero(bins == b) for b in range(bins.max() + 1)]
    def rand_sets(ix):
        cnt = np.bincount(bins[ix], minlength=len(BG)); return np.hstack([BG[b][rng.integers(0, len(BG[b]), (NR, c))] for b, c in enumerate(cnt) if c])
    def score(ab, ix):
        m = ab[rand_sets(ix)].mean(1); return (ab[ix].mean() - m.mean()) / m.std()
    uni_idx = lambda genes: np.array(sorted({gi[x] for x in genes if x in gi}), int)
    rp = D["rep"]; ce = 2 * rp / (1 + rp); wt = ce.where(rp > 0, 0.0)
    for t in tfs: CEIL.append(dict(arm=a, tf=t, panel_tf=panel(t), n_cells=int(D["nused"].get(t, 0)), replicate_r=rp[t], ceiling=ce[t], weight=wt[t]))
    W = pd.Series({p: np.nanmean([wt[t] for t in tfs if panel(t) == p]) for p in pts})
    for p in pts:
        if p not in LST: continue
        ix = {k: uni_idx(LST[p][k]) for k in LISTS}
        if len(ix["a_core"]) < MIN_A: continue
        r = dict(arm=a, tf=p, weight=W.get(p, np.nan)); sd = Rp[pi[p]].std(); ab = Ap[pi[p]]; ng = len(ab)
        for k in LISTS:
            r[f"n_{k}"] = len(ix[k])
            if len(ix[k]) >= MIN_L: r[f"effect_{k}"] = round(score(ab, ix[k]), 4); r[f"signed_{k}"] = round(-Rp[pi[p]][ix[k]].mean() / sd, 4)
            else: r[f"effect_{k}"] = np.nan; r[f"signed_{k}"] = np.nan
        resp = np.zeros(ng, bool); resp[np.argsort(-ab, kind="stable")[:int(round(ng * .05))]] = True
        for k in LISTS:
            if len(ix[k]) < MIN_L: r[f"or5_{k}"] = r[f"p5_{k}"] = r[f"logor5_{k}"] = np.nan; continue
            inl = np.zeros(ng, bool); inl[ix[k]] = True; t2 = [[int((inl & resp).sum()), int((~inl & resp).sum())], [int((inl & ~resp).sum()), int((~inl & ~resp).sum())]]
            o_, pv = stats.fisher_exact(t2); r[f"or5_{k}"] = round(o_, 4); r[f"p5_{k}"] = float(f"{pv:.3g}"); r[f"logor5_{k}"] = round(np.log((t2[0][0] + .5) * (t2[1][1] + .5) / ((t2[0][1] + .5) * (t2[1][0] + .5))), 4)
        PER.append(r)
    print(a, "kd tfs", len(tfs), "panel", len(pts), "universe", len(g), flush=True)
P = pd.DataFrame(PER); P.to_csv(f"{O}/per_tf.tsv", sep="\t", index=False, na_rep="NA"); pd.DataFrame(CEIL).to_csv(f"{O}/reliability_ceilings.tsv", sep="\t", index=False, float_format="%.4g")
rows = []; rng = np.random.default_rng(SEED)
CON = [("primary", "e_binding_only", "a_core"), ("primary", "a_core", "d_atac_only"), ("primary", "e_binding_only", "d_atac_only"), ("secondary", "a_core", None), ("secondary", "e_binding_only", None),
       ("secondary", "b_promoter_only", None), ("secondary", "c_distal_only", None), ("secondary", "b_promoter_only", "d_atac_only"), ("secondary", "c_distal_only", "d_atac_only"), ("secondary", "b_promoter_only", "c_distal_only")]
for subset, keep in (("all", lambda G: G), ("leave_NRF1_out", lambda G: G[G.tf != "NRF1"])):
    for a, G0 in P.groupby("arm", sort=False):
        G = keep(G0)
        for lev, x, y in CON:
            e = G[f"effect_{x}"] - (G[f"effect_{y}"] if y else 0); ok = e.notna(); lab = x if y is None else f"{x}_minus_{y}"
            rows.append(dict(subset=subset, arm=a, level=lev, contrast=lab, weighting="none", **bstat(e[ok].values, rng=rng)))
            wk = ok & G.weight.notna(); rows.append(dict(subset=subset, arm=a, level="secondary", contrast=lab, weighting="ceiling", **bstat(e[wk].values, G.weight[wk].values, rng)))
        for k in LISTS:
            o_ = G[f"or5_{k}"].dropna(); med = np.median(o_.values[rng.integers(0, len(o_), (NB, len(o_)))], axis=1)
            rows.append(dict(subset=subset, arm=a, level="coprimary_OR" if k in ("a_core", "e_binding_only", "d_atac_only") else "secondary_OR", contrast=f"OR_top5pct_{k}", weighting="none", n=len(o_), median_OR=round(o_.median(), 4), median_OR_ci_lo=round(np.percentile(med, 2.5), 4), median_OR_ci_hi=round(np.percentile(med, 97.5), 4), frac_OR_gt1=round((o_ > 1).mean(), 4)))
        for x, y, lev in (("e_binding_only", "a_core", "coprimary_OR"), ("a_core", "d_atac_only", "coprimary_OR"), ("e_binding_only", "d_atac_only", "coprimary_OR"), ("b_promoter_only", "d_atac_only", "secondary_OR"), ("c_distal_only", "d_atac_only", "secondary_OR")):
            e = (G[f"logor5_{x}"] - G[f"logor5_{y}"]).dropna(); rows.append(dict(subset=subset, arm=a, level=lev, contrast=f"logOR_top5pct_{x}_minus_{y}", weighting="none", **bstat(e.values, rng=rng)))
        for k in LISTS:
            s = G[f"signed_{k}"].dropna(); rows.append(dict(subset=subset, arm=a, level="descriptive_signed", contrast=k, weighting="none", n=len(s), mean=round(s.mean(), 3)))
S = pd.DataFrame(rows); S.to_csv(f"{O}/pooled.tsv", sep="\t", index=False, na_rep="NA")
n2 = (P.arm == "arm2").sum(); da = "arm2" if n2 >= 30 else "arm1"; dr = S[(S.subset == "all") & (S.arm == da) & (S.contrast == "e_binding_only_minus_a_core") & (S.weighting == "none")].iloc[0]
dec = "adopt (e) as core" if dr.ci_lo > 0 else ("keep (a): CI favours (a)" if dr.ci_hi < 0 else "keep (a): CI includes 0")
open(f"{O}/decision.txt", "w").write(f"decision arm {da} (arm2 TFs = {n2}); (e)-(a) mean {dr['mean']} CI [{dr.ci_lo}, {dr.ci_hi}] sign p {dr.sign_p}; outcome: {dec}\n")
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40); print(S.to_string(index=False)); print(open(f"{O}/decision.txt").read())
