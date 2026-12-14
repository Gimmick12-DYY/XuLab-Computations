# m79 amendment 1 (SPEC.md): the knockdown mark from the all-cell z of m78, beside the top 25 % mark. No figure change.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m79_tf_network_overview/out"; D = np.load(f"{R}/m78_cell_selection_check/out/selections.npz", allow_pickle=True); P = list(D["tfs"].astype(str)); gi = {g: k for k, g in enumerate(D["genes"].astype(str))}; Z = {"top 25 %": D["z|top25"].astype(float), "all cells": D["z|all"].astype(float)}; K63 = set(np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True)["tfs"].astype(str))
NODE = {t: [t] for t in P}; NODE["HP1"] = ["CBX1", "CBX3", "CBX5"]; NODE["ZUFSP"] = ["ZUP1"]
def zv(k, t, g): return Z[k][P.index(t), gi[g]] if g in gi else np.nan
def call(t, z): return "A has no knockdown" if not has[t] else "B not measured" if np.isnan(z) else "up" if z >= 2 else "down" if z <= -2 else "not changed"
has = {t: np.isfinite(Z["all cells"][i]).any() for i, t in enumerate(P)}; T = {}
for f in ("edges_all", "edges_figure"):
    E = pd.read_csv(f"{O}/{f}.tsv", sep="\t"); E["z_all_cells"] = [zv("all cells", a, g) for a, g in zip(E.source, E.target_gene)]; E["call_all_cells"] = [call(a, z) for a, z in zip(E.source, E.z_all_cells)]; E["source_in_63"] = E.source.isin(K63); E.to_csv(f"{O}/{f}_all_cells.tsv", sep="\t", index=False); T[f] = E; chk = [zv("top 25 %", a, g) for a, g in zip(E.source, E.target_gene)]; assert np.nanmax(np.abs(np.array(chk) - E.z)) < .01
rows = []
for k in Z:
    for nm, srcs in (("63 TFs of the top 25 %", K63), ("all usable", set(P))):
        pz = np.array([zv(k, t, v[0]) for t in P if t in srcs for u, v in NODE.items() if u != t]); pz = pz[np.isfinite(pz)]; rows.append(dict(z=k, sources=nm, set="all ordered TF pairs", measured=len(pz), changed=int((np.abs(pz) >= 2).sum())))
        for f, E in T.items(): e = E[E.source.isin(srcs)]; x = np.array([zv(k, a, g) for a, g in zip(e.source, e.target_gene)]); x = x[np.isfinite(x)]; rows.append(dict(z=k, sources=nm, set={"edges_all": "linked edges", "edges_figure": "figure edges"}[f], measured=len(x), changed=int((np.abs(x) >= 2).sum())))
C = pd.DataFrame(rows); C["changed_pct"] = 100 * C.changed / C.measured; print(C.round(2).to_string(index=False)); print(pd.crosstab(T["edges_figure"].call, T["edges_figure"].call_all_cells).to_string()); e = T["edges_figure"]; print(e[e.call.isin(["up", "down"]) | e.call_all_cells.isin(["up", "down"])][["source", "target", "z", "call", "z_all_cells", "call_all_cells"]].round(1).to_string(index=False))
with pd.ExcelWriter(f"{O}/tf_network_overview.xlsx") as w:
    for n, d in (("filter_counts", pd.read_csv(f"{O}/filter_counts.tsv", sep="\t")), ("nodes", pd.read_csv(f"{O}/nodes.tsv", sep="\t")), ("edges_figure", T["edges_figure"]), ("edges_all", T["edges_all"]), ("rates_top25_vs_all_cells", C)): d.to_excel(w, sheet_name=n, index=False)
print("done")
