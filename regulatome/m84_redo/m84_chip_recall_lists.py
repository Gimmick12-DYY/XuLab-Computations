# m84 (SPEC.md, "Added: ENCODE ChIP-seq peaks called again"), step 2. usage: build TAG TF ... (E3 and the lists) | score TAG (E4, E5)
import sys, os; AV = sys.argv[:]; WH, TAG = AV[1], AV[2]; BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; CR_ = f"{BD}/out/chip_recall"; RP_ = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; RULE_ = "hard 100 kb, share 0.02"
if WH == "build":
    NEW = AV[3:]; sys.argv = ["x", "raw"]; s_ = open(f"{BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1]); fn = lambda t: f"{CR_}/{t}_recalled_peaks.narrowPeak"
    def hit(a, b):  # rows of a that overlap a row of b by 1 bp or more
        o = np.zeros(len(a), bool)
        for c in set(a[0]):
            x = b[b[0] == c].sort_values(1); m = np.flatnonzero(a[0].values == c)
            if len(x): k = np.searchsorted(x[1].values, a[2].values[m], "left"); o[m] = (k > 0) & (np.maximum.accumulate(x[2].values)[np.maximum(k - 1, 0)] > a[1].values[m])
        return o
    def one(t):
        S = [peaks(fn(t), "narrow")]; E = regions(S[0][0], S[0][1]); a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e = E["g"][k], E["el"][k]; w = np.sqrt(a * rpm("me3" if t in RP_ else "ac", E["c"], E["s"], E["e"]))[e] * E["C"][k]; s = np.bincount(g, w, nG); h = E["keep"][k] & (w > 0) & (w >= .02 * s[g]) & OK[TFS.index(t)][g]; L = np.zeros(nG, bool); L[g[h]] = True; return t, L, len(a), len(np.unique(e[h]))
    rows = []
    for t in NEW:
        A, B = (pd.read_csv(f, sep="\t", header=None) for f in (GA_[t][1] if t in GA_ else GB_[t][0][0], fn(t))); A, B = (x[x[0].isin(CHS)].reset_index(drop=True) for x in (A, B)); r, n = hit(A, B), hit(B, A); rows.append(dict(TF=t, ENCODE_peaks_now=len(A), recalled_peaks=len(B), now_recovered=int(r.sum()), now_recovered_pct=100 * r.mean(), recalled_new=int((~n).sum()), recalled_new_pct=100 * (~n).mean(), median_strength_now=A[6].median(), median_strength_recalled=B[6].median(), median_strength_recalled_in_both=B[6][n].median(), median_strength_recalled_new=B[6][~n].median()))
    E3 = pd.DataFrame(rows); E3.to_csv(f"{CR_}/recalled_against_ENCODE_{TAG}.tsv", sep="\t", index=False); print("@@E3\n" + E3.round(2).to_csv(sep="|", index=False), flush=True)
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, len(NEW))) as p: RS = p.map(one, NEW, chunksize=1)
    Z = np.load(f"{OB}/lists_link_strength_six_raw.npz", allow_pickle=True); L0 = Z[f"chip|ac|{RULE_}"].copy(); ir = [TFS.index(t) for t in RP_]; L0[ir] = Z[f"chip|me3|{RULE_}"][ir]; L1 = L0.copy()
    for t, L, _, _ in RS: L1[TFS.index(t)] = L
    np.savez_compressed(f"{CR_}/lists_{TAG}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), now=L0, recalled=L1, new=np.array(NEW)); pd.DataFrame([dict(TF=t, peaks=n, peaks_with_a_link=k) for t, _, n, k in RS]).to_csv(f"{CR_}/counts_{TAG}.tsv", sep="\t", index=False)
else:
    c_ = open(f"{BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); T0 = T & OK; sys.argv = ["x"]; sb = open(f"{BD}/m84_original_abc_p2_boxes_with_controls.py").read(); exec(sb[:sb.index("if BIND:\n    RULE_")]); Z = np.load(f"{CR_}/lists_{TAG}.npz", allow_pickle=True); assert (Z["tfs"].astype(str) == np.array(TF)).all() and (Z["genes"].astype(str) == GEN).all(); ID = np.flatnonzero(u19); NEW = list(Z["new"].astype(str)); L = {k: Z[k] & OK for k in ("now", "recalled")}; D = {}; rg = lambda h, s: f"{h / s.mean():.2f} ({h / np.percentile(s, 97.5):.2f} to {h / max(np.percentile(s, 2.5), .5):.2f})"
    for j, k in enumerate(L):
        H, S, n = D[k] = draws(L[k], ID, T0, 20304000 + 100 * j); s = S.sum(0); G, K = n.sum(), T0[ID].sum(); f = full(L[k], u19, T0, 20304500 + j); print(f"@@E4 {k} | TFs {(n > 0).sum()} | median {np.median(n[n > 0]):.0f} ({n.min()} to {n.max()}) | pairs {G} | hits {H.sum()} | precision {100 * H.sum() / G:.2f} random {100 * s.mean() / G:.2f} | recall {100 * H.sum() / K:.1f} random {100 * s.mean() / K:.1f} | ratio {rg(H.sum(), s)} | own over swapped {f['own_over_swapped']:.3f} p {f['swap_p']:.4f}")
    for t in NEW:
        q = list(ID).index(list(TF).index(t)); o = []
        for k in L: H, S, n = D[k]; K = T0[ID[q]].sum(); o.append(f"{k}: genes {n[q]} hits {H[q]} precision {100 * H[q] / n[q]:.2f} random {100 * S[q].mean() / n[q]:.2f} recall {100 * H[q] / K:.1f} ratio {rg(H[q], S[q])}")
        print(f"@@E4TF {t} targets {T0[ID[q]].sum()} | " + " | ".join(o) + f" | genes in both {(L['now'][ID[q]] & L['recalled'][ID[q]]).sum()}")
    C0 = pd.read_csv(f"{OB}/binding_mark_100kb_peaks_with_a_link_raw.tsv", sep="\t"); C0 = C0[(C0.source == "chip") & (C0.mark == np.where(C0.TF.isin(RP_), "me3", "ac"))].set_index("TF"); C1 = pd.read_csv(f"{CR_}/counts_{TAG}.tsv", sep="\t").set_index("TF"); ln = lambda v: " ".join(f"{x:.3f}" for x in (cv(v), *np.percentile(v, (5, 25, 50, 75, 95)))); V, P_, K_ = [], 0, 0; print("@@LINES")
    for i in ID: t = TF[i]; v = F[i, np.flatnonzero(L["recalled"][i])]; c = C1.loc[t] if t in NEW else C0.loc[t]; V.append(v); P_ += int(c.peaks); K_ += int(c.peaks_with_a_link); print(t, len(v), int(c.peaks), int(c.peaks_with_a_link), ln(v), "recalled" if t in NEW else "")
    V = np.concatenate(V); print("All19", len(V), P_, K_, ln(V))
print("done")
