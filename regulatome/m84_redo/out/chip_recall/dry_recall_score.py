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
    c_ = open(f"{BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); T0 = T & OK; sys.argv = ["x"]; sb = open(f"{BD}/m84_original_abc_p2_boxes_with_controls.py").read(); exec(sb[:sb.index("if BIND:\n    H_")]); print("TAG", TAG, "CR_", CR_, "BD", BD, "RP_", RP_, "OB", OB, "F", F.shape, "cv", cv(F[0][:50]), "GEN", len(GEN), "u19", int(u19.sum()), draws.__name__, full.__name__, "T0", T0.sum()); C0 = pd.read_csv(f"{OB}/binding_mark_100kb_peaks_with_a_link_raw.tsv", sep="\t"); C0 = C0[(C0.source == "chip") & (C0.mark == np.where(C0.TF.isin(RP_), "me3", "ac"))].set_index("TF"); print("missing counts", [TF[i] for i in np.flatnonzero(u19) if TF[i] not in C0.index], C0.index.is_unique)
