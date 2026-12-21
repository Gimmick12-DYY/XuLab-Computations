"""Analysis B: context-specific sub-networks and partner-shift ranking.

Within each group of A co-bound bins (>=3 TFs positive) compute the TF x TF
Spearman network on 5-level statuses; compare with the complement. Per TF:
shift = 1 - cosine(partner row in group, partner row in complement), self excluded.
Null: permute group labels within strata (npos decile x distance-to-TSS decile).
Also: EZH2 classical vs non-classical module (Polycomb vs other states).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfnet_common import *  # noqa

NPERM = int(os.environ.get("NPERM", 1000))
NV = 5
MIN_POS_IN_GROUP = 30
rng = np.random.default_rng(7)
out = f"{OUT}/B_context"
os.makedirs(out, exist_ok=True)

bins, status, tfs = load_status()
p = len(tfs)
cob = bins["npos"].to_numpy() >= 3
bins_c = bins[cob].reset_index(drop=True)
S = status[cob].astype(np.int64)
print(f"co-bound bins {len(S):,}", flush=True)
O = onehot(S)


def clique_bins(path, bi):
    cl = pd.read_csv(path, sep="\t")
    regs = [r for s in cl["regions"] for r in s.split(";")]
    rr = parse_regions(regs)
    return bi.lookup(rr.chrom.values, rr.start.values, rr.end.values)


def edge_bins(path, bi):
    e = pd.read_csv(path, sep="\t", usecols=["peak1", "peak2"])
    a, b = parse_regions(e.peak1.values), parse_regions(e.peak2.values)
    ia = bi.lookup(a.chrom.values, a.start.values, a.end.values)
    ib = bi.lookup(b.chrom.values, b.start.values, b.end.values)
    return np.concatenate([ia, ib])


# ---- groupings over co-bound bins: name -> (subset mask, labels)
bi_all = BinIndex(bins)
cob_index = np.full(len(bins), -1); cob_index[np.where(cob)[0]] = np.arange(cob.sum())


def as_cob_mask(idx_all):
    idx_all = idx_all[idx_all >= 0]
    m = np.zeros(len(S), dtype=bool)
    j = cob_index[idx_all]
    m[j[j >= 0]] = True
    return m


groupings = {}
hm = bins_c["chromhmm_group"].to_numpy()
sub = hm != "NA"
groupings["chromhmm"] = (sub, hm)
mapping_log = {}
for tag, ekey, ckey in (("ourrun", "rbbp4_ourrun_edges", "rbbp4_ourrun_cliques"),
                        ("gold", "rbbp4_gold_edges", "rbbp4_gold_cliques")):
    ea = edge_bins(PATHS[ekey], bi_all)
    ca = clique_bins(PATHS[ckey], bi_all)
    am, cm = as_cob_mask(ea), as_cob_mask(ca)
    mapping_log[tag] = dict(anchor_ends=int(len(ea)), anchor_ends_mapped=int((ea >= 0).sum()),
                            anchor_bins=int(len(np.unique(ea[ea >= 0]))), anchor_bins_cobound=int(am.sum()),
                            clique_regions=int(len(ca)), clique_regions_mapped=int((ca >= 0).sum()),
                            clique_bins_cobound=int(cm.sum()))
    groupings[f"rbbp4_{tag}_anchor"] = (np.ones(len(S), bool), np.where(am, "anchor", "non_anchor"))
    groupings[f"rbbp4_{tag}_clique"] = (np.ones(len(S), bool), np.where(cm, "clique", "non_clique"))
print(json.dumps(mapping_log, indent=1), flush=True)


def strata_for(mask):
    b = bins_c[mask]
    q1 = pd.qcut(b["npos"].rank(method="first"), 10, labels=False)
    d = b["dist_tss"].fillna(b["dist_tss"].max())
    q2 = pd.qcut(d.rank(method="first"), 10, labels=False)
    st = (q1 * 10 + q2).to_numpy()
    return [np.where(st == k)[0] for k in np.unique(st)]


def networks(Osub, labels, groups, Gtot):
    res = {}
    for g in groups:
        idx = np.where(labels == g)[0]
        Og = Osub[idx]
        Gg = Og.T @ Og
        res[g] = (spearman_from_joint(Gg, p), spearman_from_joint(Gtot - Gg, p))
    return res


def shifts(sg, sc):
    a = np.nan_to_num(sg.copy()); b = np.nan_to_num(sc.copy())
    np.fill_diagonal(a, 0); np.fill_diagonal(b, 0)
    num = (a * b).sum(1)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - num / den


summary = {"mapping": mapping_log}
for gname, (mask, lab_all) in groupings.items():
    Osub = O[mask]
    labels = lab_all[mask]
    Gtot = Osub.T @ Osub
    groups = [g for g in pd.unique(labels)]
    if len(groups) == 2:  # binary: test only the "in" side (shift is symmetric)
        groups = [g for g in groups if not g.startswith("non_")]
    groups = sorted(groups)
    obs = networks(Osub, labels, groups, Gtot)
    obs_shift = {g: shifts(*obs[g]) for g in groups}
    strata = strata_for(mask)
    ge = {g: np.zeros(p) for g in groups}
    nullsum = {g: np.zeros(p) for g in groups}
    for it in range(NPERM):
        lp = labels.copy()
        for idx in strata:
            lp[idx] = labels[idx[rng.permutation(len(idx))]]
        nw = networks(Osub, lp, groups, Gtot)
        for g in groups:
            sh = shifts(*nw[g])
            ge[g] += np.nan_to_num(sh, nan=-1) >= np.nan_to_num(obs_shift[g], nan=np.inf)
            nullsum[g] += np.nan_to_num(sh)
        if it % 100 == 0:
            print(gname, "perm", it, flush=True)
    summary[gname] = {}
    for g in groups:
        sg, sc = obs[g]
        idx = np.where(labels == g)[0]
        npos_g = (S[mask][idx] >= 3).sum(0)
        pv = (ge[g] + 1) / (NPERM + 1)
        pv[np.isnan(obs_shift[g])] = np.nan
        df = pd.DataFrame({"TF": tfs, "shift": obs_shift[g], "null_mean_shift": nullsum[g] / NPERM,
                           "p_emp": pv, "q_BH": bh(pv), "n_pos_bins_in_group": npos_g, "n_bins_group": len(idx)})
        df = df.sort_values(["q_BH", "shift"], ascending=[True, False])
        df.to_csv(f"{out}/{gname}__{g}_shift.tsv", sep="\t", index=False, float_format="%.4g")
        write_matrix(sg, tfs, f"{out}/{gname}__{g}_spearman.tsv")
        write_matrix(sc, tfs, f"{out}/{gname}__{g}_complement_spearman.tsv")
        iu = np.triu_indices(p, 1)
        ok_tf = npos_g >= MIN_POS_IN_GROUP
        pairs = pd.DataFrame({"TF1": np.array(tfs)[iu[0]], "TF2": np.array(tfs)[iu[1]],
                              "r_group": sg[iu], "r_complement": sc[iu]})
        pairs["delta"] = pairs.r_group - pairs.r_complement
        pairs = pairs[ok_tf[iu[0]] & ok_tf[iu[1]]].dropna()
        pairs.sort_values("delta", ascending=False).to_csv(f"{out}/{gname}__{g}_pair_delta.tsv", sep="\t",
                                                           index=False, float_format="%.4f")
        top = df[df.n_pos_bins_in_group >= MIN_POS_IN_GROUP].head(10)
        summary[gname][g] = dict(
            n_bins=int(len(idx)),
            top_shift=top[["TF", "shift", "null_mean_shift", "q_BH"]].round(4).values.tolist(),
            n_q05=int((df.q_BH <= 0.05).sum()),
            gain=pairs.nlargest(8, "delta")[["TF1", "TF2", "r_group", "r_complement", "delta"]].round(3).values.tolist(),
            loss=pairs.nsmallest(8, "delta")[["TF1", "TF2", "r_group", "r_complement", "delta"]].round(3).values.tolist())
    print(gname, json.dumps(summary[gname], indent=1, default=float), flush=True)

# ---- EZH2 classical vs non-classical
e = tfs.index("EZH2")
pc = bins_c["chromhmm"].isin(POLYCOMB_STATES).to_numpy()
known = bins_c["chromhmm"].to_numpy() != "NA"
ez = S[:, e] >= 3
A_ = ez & pc
B_ = ez & ~pc & known
rows = []
sp_pc = spearman_from_status(S[pc & known]); sp_ot = spearman_from_status(S[~pc & known])
for j, tf in enumerate(tfs):
    if j == e:
        continue
    a1 = int((S[A_, j] >= 3).sum()); b1 = int((S[B_, j] >= 3).sum())
    na, nb = int(A_.sum()), int(B_.sum())
    fa, fb = a1 / na, b1 / nb
    orr, pv = fisher_exact([[a1, na - a1], [b1, nb - b1]])
    rows.append(dict(TF=tf, frac_copos_PcG=fa, frac_copos_other=fb,
                     log2_ratio=np.log2((fa + 1e-4) / (fb + 1e-4)), fisher_OR=orr, p=pv,
                     r_EZH2_PcG_bins=sp_pc[e, j], r_EZH2_other_bins=sp_ot[e, j],
                     delta_r=sp_pc[e, j] - sp_ot[e, j]))
ezdf = pd.DataFrame(rows)
ezdf["q_BH"] = bh(ezdf.p.values)
ezdf.sort_values("log2_ratio", ascending=False).to_csv(f"{out}/EZH2_PcG_vs_other.tsv", sep="\t",
                                                       index=False, float_format="%.4g")
sig = ezdf[ezdf.q_BH <= 0.05]
summary["EZH2"] = dict(
    n_EZH2pos_PcG=int(A_.sum()), n_EZH2pos_other=int(B_.sum()),
    classical_PcG=sig.nlargest(12, "log2_ratio")[["TF", "frac_copos_PcG", "frac_copos_other", "log2_ratio", "q_BH", "delta_r"]].round(4).values.tolist(),
    nonclassical_other=sig.nsmallest(12, "log2_ratio")[["TF", "frac_copos_PcG", "frac_copos_other", "log2_ratio", "q_BH", "delta_r"]].round(4).values.tolist(),
    by_delta_r_PcG=ezdf.nlargest(8, "delta_r")[["TF", "r_EZH2_PcG_bins", "r_EZH2_other_bins", "delta_r"]].round(3).values.tolist(),
    by_delta_r_other=ezdf.nsmallest(8, "delta_r")[["TF", "r_EZH2_PcG_bins", "r_EZH2_other_bins", "delta_r"]].round(3).values.tolist())
print(json.dumps(summary["EZH2"], indent=1, default=float))
with open(f"{out}/B_report.json", "w") as fh:
    json.dump(summary, fh, indent=1, default=float)
print("done")
