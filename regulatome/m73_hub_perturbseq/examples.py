# m73 Addendum 1: SE hub (panel g-i) and panel f promoter hub genes, per gene: knockdown of the TFs on that gene's hub edges vs other TFs.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; B = f"{R}/m73_hub_perturbseq"; SD = f"{X}/paper_figures/figure3/source_data"
UG = np.load(f"{R}/m9_abc_diagnosis/work/responses_arm2.npz", allow_pickle=True)["genes"].astype(str); gi = {g: k for k, g in enumerate(UG)}
NZ = np.load(f"{R}/m67_fc_cutoff_distribution/out/noise_z.npz", allow_pickle=True); TFS = list(NZ["tfs"].astype(str)); ZF = np.nan_to_num(NZ["z_full"].astype(float)); ti = {t: i for i, t in enumerate(TFS)}
T25 = pd.read_csv(f"{R}/m23_sgrna_top25/out/observed_kd_top25.tsv.gz", sep="\t", usecols=["tf", "gene", "z_top25"])
Z = T25.pivot(index="tf", columns="gene", values="z_top25").reindex(index=TFS, columns=UG).values.astype(float)
for i, t in enumerate(TFS):
    for o in {"HP1": ["CBX1", "CBX3", "CBX5"], "ZUFSP": ["ZUP1"]}.get(t, [t]):
        if o in gi: Z[i, gi[o]] = np.nan
rows = []
# SE hub: every hub edge with a promoter end; gene = promoter label
E = pd.read_csv(f"{SD}/se_hub_edges.tsv", sep="\t"); G = {}
for e in E.itertuples():
    for lab, cls in ((e.label_a, e.cls_a), (e.label_b, e.cls_b)):
        if cls == "promoter":
            for gg in lab.split()[0].split("/"): G.setdefault(gg, set()).update(e.tfs.split(","))
for g, ts in G.items(): rows.append(("super-enhancer hub (chr19, panels g-i)", g, ts))
# panel f: 10 most widely shared promoter-enhancer edges > 25 kb, one per locus (kept = ChromHMM enhancer)
F = pd.read_csv(f"{SD}/f_promoter_edges_ccre.tsv", sep="\t"); F = F[(F.kept == "yes") & (F.distance_kb > 25)].sort_values(["n_tfs", "distance_kb"], ascending=[False, False])
seen = []
for e in F.itertuples():
    if any(abs(int(e.promoter_region.split(":")[1].split("-")[0]) - p) < 1e6 and e.promoter_region.split(":")[0] == c for c, p in seen): continue
    seen.append((e.promoter_region.split(":")[0], int(e.promoter_region.split(":")[1].split("-")[0])))
    for g in str(e.promoter_genes).replace("/", ",").split(","): rows.append((f"promoter hub, panel f ({e.promoter_region} - {e.distal_region}, {e.n_tfs} TFs)", g, set(e.tfs.split(","))))
    if len(seen) == 10: break
rng = np.random.default_rng(20261211); NP = 10000; out = []
def stat(z, s):
    a = np.abs(z); return a[s].mean() - a[~s].mean()
for hub, g, ts in rows:
    if g not in gi: out.append({"hub": hub, "gene": g, "note": "gene not testable in Perturb-seq"}); continue
    j = gi[g]; ok = np.isfinite(Z[:, j]); z = Z[ok, j]; tl = np.array(TFS)[ok]; s = np.isin(tl, list(ts))
    shared_kd = sorted(set(ts) & set(tl)); n = int(s.sum())
    if n == 0: out.append({"hub": hub, "gene": g, "TFs on the gene's hub edges": ",".join(sorted(ts)), "note": "none of these TFs has a usable knockdown"}); continue
    obs = stat(z, s); nul = np.array([stat(z, np.isin(np.arange(len(z)), rng.choice(len(z), n, replace=False))) for _ in range(NP)])
    ctl = [stat(ZF[d][ok, j], s) for d in range(len(ZF))]
    out.append({"hub": hub, "gene": g, "TFs on the gene's hub edges": ",".join(sorted(ts)), "of those with knockdown": ",".join(shared_kd), "n": n,
                "their z": ",".join(f"{t}:{v:+.1f}" for t, v in zip(tl[s], z[s])), "hits |z|>=2 (sharing TFs)": int((np.abs(z[s]) >= 2).sum()),
                "hits |z|>=2 (other TFs)": f"{int((np.abs(z[~s]) >= 2).sum())} of {int((~s).sum())}",
                "mean |z| sharing - other": obs, "label-swap p (one-sided)": (1 + (nul >= obs).sum()) / (1 + NP),
                "control draws, same stat (min..max)": f"{min(ctl):+.2f}..{max(ctl):+.2f}"})
O = pd.DataFrame(out); pd.set_option("display.width", 250); print(O.drop(columns=["their z"], errors="ignore").to_string())
O.to_excel(f"{B}/out/hub_examples.xlsx", index=False)
