# m73 Addendum 2 (user 12-11): plain lookup, no test. Each example hub gene x the TFs on its hub edges: knockdown log2 fold change and z.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; B = f"{R}/m73_hub_perturbseq"; SD = f"{X}/paper_figures/figure3/source_data"
UG = np.load(f"{R}/m9_abc_diagnosis/work/responses_arm2.npz", allow_pickle=True)["genes"].astype(str); gi = {g: k for k, g in enumerate(UG)}
TFS = list(np.load(f"{R}/m67_fc_cutoff_distribution/out/noise_z.npz", allow_pickle=True)["tfs"].astype(str)); ti = {t: i for i, t in enumerate(TFS)}
T25 = pd.read_csv(f"{R}/m23_sgrna_top25/out/observed_kd_top25.tsv.gz", sep="\t", usecols=["tf", "gene", "z_top25"])
Z = T25.pivot(index="tf", columns="gene", values="z_top25").reindex(index=TFS, columns=UG).values.astype(float)
FU = np.load(f"{R}/m50_stage1_log2fc/out/unit_mean_cp10k.npz", allow_pickle=True); u_ = FU["units"].astype(str); g_ = pd.Series(np.arange(len(FU["genes"])), index=FU["genes"].astype(str)); g_ = g_[~g_.index.duplicated(keep="last")]
AL = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; KD, NC = {}, {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); KD.setdefault(t, []).append(FU["kd_cp10k"][k]); NC.setdefault(t, []).append(FU["ntc_cp10k"][k])
def fc(t, g):
    if t not in KD or g not in g_.index: return np.nan, np.nan, np.nan
    j = g_[g]; a = np.mean([x[j] for x in KD[t]]); b = np.mean([x[j] for x in NC[t]]); return np.log2((a + .1) / (b + .1)), b, a
rows = []
E = pd.read_csv(f"{SD}/se_hub_edges.tsv", sep="\t"); G = {}
for e in E.itertuples():
    for lab, cls in ((e.label_a, e.cls_a), (e.label_b, e.cls_b)):
        if cls == "promoter":
            for gg in lab.split()[0].split("/"): G.setdefault(gg, set()).update(e.tfs.split(","))
for g, ts in G.items(): rows.append(("Super-enhancer hub (chr19)", g, ts))
F = pd.read_csv(f"{SD}/f_promoter_edges_ccre.tsv", sep="\t"); F = F[(F.kept == "yes") & (F.distance_kb > 25)].sort_values(["n_tfs", "distance_kb"], ascending=[False, False]); seen = []
for e in F.itertuples():
    c, p = e.promoter_region.split(":")[0], int(e.promoter_region.split(":")[1].split("-")[0])
    if any(abs(p - q) < 1e6 and c == cc for cc, q in seen): continue
    seen.append((c, p))
    for g in str(e.promoter_genes).replace("/", ",").split(","): rows.append(("Promoter hub (panel f)", g, set(e.tfs.split(","))))
    if len(seen) == 10: break
out = []
for hub, g, ts in rows:
    for t in sorted(ts):
        l, b, a = fc(t, g); z = Z[ti[t], gi[g]] if (t in ti and g in gi) else np.nan
        out.append({"hub": hub, "gene": g, "TF": t, "TF has knockdown": t in ti, "gene measured": g in g_.index, "control CP10k": b, "knockdown CP10k": a,
                    "log2 fold change": l, "z": z, "change (|z| >= 2)": ("up" if z >= 2 else "down" if z <= -2 else "no") if np.isfinite(z) else "n/a"})
O = pd.DataFrame(out); O.to_excel(f"{B}/out/hub_examples_fold_change.xlsx", index=False)
S = O[O["TF has knockdown"] & O["gene measured"] & O.z.notna()]
pd.set_option("display.max_colwidth", 400); print(S.groupby(["hub", "gene"]).apply(lambda d: f"{len(d)} TFs | changed {int(d['change (|z| >= 2)'].isin(['up', 'down']).sum())} | median log2FC {d['log2 fold change'].median():+.2f} | " + ", ".join(f"{t}:{l:+.2f}{'*' if c in ('up', 'down') else ''}" for t, l, c in zip(d.TF, d['log2 fold change'], d['change (|z| >= 2)']))).to_string())
for hub in S.hub.unique():
    d = S[S.hub == hub]; M = d.pivot(index="gene", columns="TF", values="log2 fold change"); Zm = d.pivot(index="gene", columns="TF", values="z").reindex_like(M)
    fig, ax = plt.subplots(figsize=(0.32 * M.shape[1] + 2.2, 0.32 * M.shape[0] + 1.6)); v = 0.6
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M.values[i, j]): ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#EEEEEE"))
            elif abs(Zm.values[i, j]) >= 2: ax.text(j, i, "*", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=90, fontsize=7); ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=8)
    ax.set_title(f"{hub}: knockdown of the TFs on each gene's hub edges\ngrey = TF not on that gene's edges; * = |z| >= 2", fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=.7); cb.set_label("log2 fold change (knockdown / control)", fontsize=7); fig.tight_layout()
    nm = "se_hub" if hub.startswith("Super") else "promoter_hub"
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{B}/plots/fold_change_{nm}.{ext}", dpi=200)
