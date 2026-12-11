# m73 (SPEC.md, commit 339bfad): Figure 3 hub genes vs knockdown of the TFs that share the hub. Swap + depth-matched nulls.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; B = f"{R}/m73_hub_perturbseq"; O = f"{B}/out"; PL = f"{B}/plots"
os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
sys.path.insert(0, f"{X}/figures_paletteC"); import regulome_palette as rp
NB = f"{R}/m2c_abc_canonical/results/HEK293T_hicfixed"; SEED = 20261211; QK = os.environ.get("M73_QUICK") == "1"
NS, BURN, THIN = (50, 2000, 50) if QK else (1000, 20000, 300); ND = 50 if QK else 1000
H = np.load(f"{B}/work/hub_matrices.npz", allow_pickle=True); TF79 = list(H["tfs"].astype(str)); UG = H["genes"].astype(str); NG = len(UG); gi = {g: k for k, g in enumerate(UG)}
NZ = np.load(f"{R}/m67_fc_cutoff_distribution/out/noise_z.npz", allow_pickle=True); TFS = list(NZ["tfs"].astype(str)); ZF = NZ["z_full"].astype(float)
T25 = pd.read_csv(f"{R}/m23_sgrna_top25/out/observed_kd_top25.tsv.gz", sep="\t", usecols=["tf", "gene", "z_top25"])
Z = T25.pivot(index="tf", columns="gene", values="z_top25").reindex(index=TFS, columns=UG).values.astype(float); OWN = {"HP1": ["CBX1", "CBX3", "CBX5"], "ZUFSP": ["ZUP1"]}
for i, t in enumerate(TFS):
    for o in OWN.get(t, [t]):
        if o in gi: Z[i, gi[o]] = np.nan
OK = np.isfinite(Z); assert ZF.shape[1:] == Z.shape
kd = np.load(f"{R}/m4_validation/kd_response/out_v2/arm2_all_cell/kd_response.npz", allow_pickle=True); keep = kd["ntc_detect"] >= .1
ex = pd.Series(kd["ntc_mean"][keep], index=kd["genes"][keep].astype(str)); ex = ex[~ex.index.duplicated(keep="last")].reindex(UG).fillna(0).values
TB_ = pd.read_csv(f"{NB}/Neighborhoods/GeneList.TSS1kb.bed", sep="\t", header=None, usecols=[3], names=["g"]); AT_ = pd.read_csv(f"{NB}/Neighborhoods/Genes.TSS1kb.ATAC.omniatac_merged.tn5.tagAlign.gz.CountReads.bedgraph", sep="\t", header=None, usecols=[3], names=["n"])
at = pd.Series(AT_.n.values, index=TB_.g.values); at = at[~at.index.duplicated(keep="last")].reindex(UG).fillna(0).values
dec = lambda v: pd.qcut(pd.Series(v).rank(method="first"), 10, labels=False).values; DEX, DAT = dec(ex), dec(at)
BROAD = {"RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"}
ti = {t: i for i, t in enumerate(TFS)}

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
def curveball(M, rng):
    M = M.copy(); n = len(M); out = []
    for k in range(BURN + NS * THIN):
        i, j = rng.choice(n, 2, replace=False); a, b = M[i], M[j]; d = a ^ b
        if d.any():
            idx = np.flatnonzero(d); na = int((a & d).sum()); rng.shuffle(idx); a[idx] = False; b[idx] = False; a[idx[:na]] = True; b[idx[na:]] = True
        if k >= BURN and (k - BURN) % THIN == THIN - 1: out.append(M.copy())
    return out
def matched_draws(Hm, pools, rng):
    """per TF row: ND draws of len(row) genes from its pool, matched on expression x ATAC decile; a short stratum borrows from the nearest strata."""
    D = []; ST = DEX * 10 + DAT
    for r, pool in zip(Hm, pools):
        g = np.flatnonzero(r); pool = np.flatnonzero(pool)
        if len(g) == 0 or len(pool) < len(g): D.append(None); continue
        bk = {s: pool[ST[pool] == s] for s in np.unique(ST[pool])}; need = pd.Series(ST[g]).value_counts()
        order = {s: sorted(bk, key=lambda s2: (abs(s2 // 10 - s // 10) + abs(s2 % 10 - s % 10), s2)) for s in need.index}
        dr = np.zeros((ND, len(g)), int)
        for d in range(ND):
            perm, ptr, pick = {}, {}, []
            for s, k in need.items():
                for s2 in order[s]:
                    if s2 not in perm: perm[s2] = rng.permutation(bk[s2]); ptr[s2] = 0
                    tk = min(k, len(perm[s2]) - ptr[s2]); pick.extend(perm[s2][ptr[s2]:ptr[s2] + tk]); ptr[s2] += tk; k -= tk
                    if k == 0: break
            dr[d] = pick
        D.append(dr)
    return D

TLAB = {"|z| >= 2": 2.0, "|z| >= 3": 3.0}
def targets(zm, thr): z = np.nan_to_num(zm); return (np.abs(z) >= thr)

def run(arm, Hfull, tfsel, label):
    rows = [ti[t] for t in tfsel]; Hm = np.vstack([Hfull[TF79.index(t)] for t in tfsel])
    U = OK[rows].all(0); Hm = Hm & U; k = Hm.any(1); rows = [r for r, x in zip(rows, k) if x]; tf_ = [t for t, x in zip(tfsel, k) if x]; Hm = Hm[k]
    cols = np.flatnonzero(Hm.any(0)); rng = np.random.default_rng(SEED)
    print(arm, label, "TFs", len(tf_), "genes", len(cols), "pairs", int(Hm.sum()), flush=True)
    Hc = Hm[:, cols]; S = curveball(Hc, rng)
    hubpool = Hm.any(0)[None, :] & ~Hm; allpool = U[None, :] & ~Hm
    DA = matched_draws(Hm, hubpool, rng); DBb = matched_draws(Hm, allpool, rng)
    res, per = [], []
    zsets = [("real", None)] + [(f"control draw {d + 1}", d) for d in range(len(ZF))]
    for tn, thr in TLAB.items():
        for zn, d in zsets:
            T = targets(Z[rows] if d is None else ZF[d][rows], thr) & U
            obs = (Hm & T).sum(1); Tc = T[:, cols]; sw = np.array([(s & Tc).sum(1) for s in S])
            na = np.array([T[i, DA[i]].sum(1) if DA[i] is not None else np.full(ND, np.nan) for i in range(len(rows))]).T
            nb = np.array([T[i, DBb[i]].sum(1) if DBb[i] is not None else np.full(ND, np.nan) for i in range(len(rows))]).T
            okA = np.array([x is not None for x in DA]); okB = np.array([x is not None for x in DBb])
            P = lambda o, n: (1 + (n >= o).sum()) / (1 + len(n))
            s_sw = sw.sum(1); s_a = na[:, okA].sum(1); s_b = nb[:, okB].sum(1)
            res.append({"arm": arm, "TF set": label, "target rule": tn, "knockdown": zn, "TFs": len(rows), "hub genes": len(cols), "TF-gene hub pairs": int(Hm.sum()),
                        "in both (observed)": int(obs.sum()), "share of hub pairs that are targets %": 100 * obs.sum() / Hm.sum(),
                        "swap null mean": s_sw.mean(), "observed / swap null": obs.sum() / s_sw.mean(), "swap p": P(obs.sum(), s_sw),
                        "matched other-hub null mean (2a)": s_a.mean(), "observed / 2a": obs[okA].sum() / s_a.mean(), "2a p": P(obs[okA].sum(), s_a),
                        "matched all-gene null mean (2b)": s_b.mean(), "observed / 2b": obs[okB].sum() / s_b.mean(), "2b p": P(obs[okB].sum(), s_b)})
            pt = pd.DataFrame({"arm": arm, "TF set": label, "target rule": tn, "knockdown": zn, "TF": tf_, "hub genes": Hm.sum(1), "targets among hub genes": obs,
                               "share %": 100 * obs / Hm.sum(1), "swap null mean": sw.mean(0), "swap p": [P(obs[i], sw[:, i]) for i in range(len(rows))],
                               "2a null mean": np.nanmean(na, 0), "2a p": [P(obs[i], na[:, i]) if okA[i] else np.nan for i in range(len(rows))],
                               "2b null mean": np.nanmean(nb, 0), "2b p": [P(obs[i], nb[:, i]) if okB[i] else np.nan for i in range(len(rows))]})
            pt["swap q"] = bh(pt["swap p"]); m = pt["2a p"].notna(); pt["2a q"] = np.nan; pt.loc[m, "2a q"] = bh(pt.loc[m, "2a p"]); m = pt["2b p"].notna(); pt["2b q"] = np.nan; pt.loc[m, "2b q"] = bh(pt.loc[m, "2b p"])
            pt["passes (swap q < 0.1 and 2a q < 0.1)"] = (pt["swap q"] < .1) & (pt["2a q"] < .1)
            res[-1]["TFs passing"] = int(pt["passes (swap q < 0.1 and 2a q < 0.1)"].sum()); per.append(pt)
            if zn == "real" and tn == "|z| >= 2": res[-1]["_sw"] = s_sw; res[-1]["_a"] = s_a
    return res, pd.concat(per), (Hm, rows, tf_, DA, DBb)

ARMS = {"A shared edges > 25 kb (main)": H["A_gt25kb"], "A2 all shared edges": H["A_all"], "B own modules": H["B_own"]}
base = [t for t in TFS if t in TF79]
SETS = {"all": base, "without broad TFs": [t for t in base if t not in BROAD], "without ETS2": [t for t in base if t != "ETS2"]}
RES, PER, KEEPX = [], [], {}
for an, Hf in ARMS.items():
    for sn, ts in SETS.items():
        if QK and sn != "all": continue
        r, p, kx = run(an, Hf, ts, sn); RES += r; PER.append(p); KEEPX[(an, sn)] = kx
RS = pd.DataFrame(RES); PT = pd.concat(PER)
# declared reading
def reading(an, sn="all"):
    g = RS[(RS.arm == an) & (RS["TF set"] == sn) & (RS["target rule"] == "|z| >= 2")]; m = g[g.knockdown == "real"].iloc[0]; c = g[g.knockdown != "real"]
    eff = m["observed / swap null"]; size = "small" if eff < 1.05 else ("modest" if eff <= 1.20 else "clear")
    above = eff > c["observed / swap null"].max()
    if m["swap p"] < .01 and eff >= 1.10 and m["2a p"] < .05 and above: v = "supports the idea"
    elif m["swap p"] >= .05: v = "no TF-specific signal"
    else: v = "weak / inconclusive"
    return v, m, c, size, above
README = []
for an in ARMS:
    v, m, c, size, above = reading(an)
    README.append(f"{an}: {v}. In both {m['in both (observed)']} of {m['TF-gene hub pairs']} hub pairs ({m['share of hub pairs that are targets %']:.1f} %); observed / swap null {m['observed / swap null']:.3f} ({size}), swap p {m['swap p']:.3f}; "
                  f"observed / matched other-hub genes (2a) {m['observed / 2a']:.3f}, p {m['2a p']:.3f}; observed / matched ordinary genes (2b) {m['observed / 2b']:.3f}, p {m['2b p']:.3f}; "
                  f"control draws observed / swap null {c['observed / swap null'].min():.3f}-{c['observed / swap null'].max():.3f} (real above all: {above}); TFs passing {m['TFs passing']} vs control draws mean {c['TFs passing'].mean():.1f}, max {c['TFs passing'].max()}.")
README += ["Main reading = arm A (shared module edges > 25 kb), |z| >= 2, all TFs. Other arms, |z| >= 3 and TF subsets are side readings (SPEC).",
           f"Swap null = curveball, {NS} samples, burn-in {BURN}, {THIN} trades apart. Matched nulls = {ND} draws, expression decile x promoter ATAC decile. Seed {SEED}. Spec commit 339bfad."]
print("\n".join(README), flush=True)
HG = pd.read_csv(f"{B}/work/shared_edges_gt25kb_genes.tsv", sep="\t")
with pd.ExcelWriter(f"{O}/hub_perturbseq{'_quick' if QK else ''}.xlsx") as w:
    pd.DataFrame({"README": README}).to_excel(w, sheet_name="README", index=False)
    RS.drop(columns=[c for c in RS.columns if c.startswith("_")]).to_excel(w, sheet_name="Pooled", index=False)
    PT[PT.knockdown == "real"].to_excel(w, sheet_name="Per_TF", index=False)
    PT[PT.knockdown != "real"].to_excel(w, sheet_name="Per_TF_control_draws", index=False)
    HG.to_excel(w, sheet_name="Hub_edges_genes", index=False)
# plots
rp.use() if hasattr(rp, "use") else None
INK, GRY, OBS = "#1A1A1A", "#9A9A9A", "#C8553D"
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, an in zip(ax, ARMS):
    m = RS[(RS.arm == an) & (RS["TF set"] == "all") & (RS["target rule"] == "|z| >= 2") & (RS.knockdown == "real")].iloc[0]
    a.hist(m["_sw"], bins=30, color=GRY, alpha=.8, label="TF labels swapped"); a.hist(m["_a"], bins=30, histtype="step", color=INK, lw=1, label="depth-matched other hub genes")
    a.axvline(m["in both (observed)"], color=OBS, lw=2, label="observed")
    a.set_title(f"{an}\nobs/swap {m['observed / swap null']:.2f}, p {m['swap p']:.2g}", fontsize=9); a.set_xlabel("hub pairs where the knockdown\nchanges the gene (|z| >= 2)", fontsize=8)
ax[0].set_ylabel("null draws"); ax[0].legend(fontsize=7, frameon=False); fig.tight_layout()
for e in ("png", "pdf", "svg"): fig.savefig(f"{PL}/pooled_null{'_quick' if QK else ''}.{e}", dpi=200)
# per TF: real vs control draws, arm A and B
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, an in zip(ax, ["A shared edges > 25 kb (main)", "B own modules"]):
    q = PT[(PT.arm == an) & (PT["TF set"] == "all") & (PT["target rule"] == "|z| >= 2")]
    r = q[q.knockdown == "real"].sort_values("hub genes"); c = q[q.knockdown != "real"]
    x = np.log2((r["targets among hub genes"] + .5) / (r["2a null mean"] + .5)); y = -np.log10(r["swap p"])
    xc = np.log2((c["targets among hub genes"] + .5) / (c["2a null mean"] + .5)); yc = -np.log10(c["swap p"])
    a.scatter(xc, yc, s=6, color=GRY, alpha=.4, label="control draws (no knockdown)"); a.scatter(x, y, s=np.clip(r["hub genes"], 8, 120), color=OBS, alpha=.8, edgecolor=INK, lw=.3, label="real knockdown (size = hub genes)")
    for _, rr in r[(y > 1.3) | (r.TF == "RBBP4")].iterrows(): a.annotate(rr.TF, (np.log2((rr["targets among hub genes"] + .5) / (rr["2a null mean"] + .5)), -np.log10(rr["swap p"])), fontsize=7)
    a.axvline(0, color=GRY, lw=.6); a.axhline(-np.log10(.05), color=GRY, lw=.6, ls="--"); a.set_title(an, fontsize=9)
    a.set_xlabel("log2 (targets among the TF's hub genes / depth-matched other hub genes)", fontsize=8); a.set_ylabel("-log10 swap p", fontsize=8)
ax[0].legend(fontsize=7, frameon=False); fig.tight_layout()
for e in ("png", "pdf", "svg"): fig.savefig(f"{PL}/per_tf{'_quick' if QK else ''}.{e}", dpi=200)
# RBBP4 strip: RBBP4 is not among the 63 Perturb-seq TFs with a usable knockdown, so the SPEC worked example cannot be drawn.
print("RBBP4 in Perturb-seq TFs:", "RBBP4" in ti, flush=True)
print("done", flush=True)
