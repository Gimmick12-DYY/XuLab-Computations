# m84 (SPEC.md, "Added: ChIP-seq, raw, imputed and random genes in one box plot"), step 1: the P2 lists (published ABC, own peaks added as sites, 0.02) for the unmasked imputed standard peaks, and the number of peaks put in for every source.
import textwrap
src_p2 = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_p2_build.py").read(); i_m = src_p2.index('if __name__ == "__main__":\n'); head = src_p2[:i_m]; a_ = '"std": "ours, p 1e-5 and q 1e-2"}'; assert head.count(a_) == 1; exec(head.replace(a_, a_[:-1] + ', "impstd": "imputed unmasked, p 1e-5 and q 1e-2"}'))
peaks_raw = peaks_of
def peaks_of(t, src):
    if src != "impstd": return peaks_raw(t, src)
    if f"impstd|{t}" not in SB: return np.array([], str), np.array([], np.int64), np.array([], np.int64)
    b = SB[f"impstd|{t}"]; return BC_[b], BS_[b], BS_[b] + 1000
def regions(a_):  # peaks on the chromosomes used, overlapping ones merged
    t, src = a_; c, s, e = peaks_of(t, src); n = 0
    for ch in CHS:
        q = np.flatnonzero(c == ch)
        if len(q): q = q[np.argsort(s[q], kind="stable")]; n += 1 + int((s[q][1:] >= np.maximum.accumulate(e[q])[:-1]).sum())
    return dict(TF=t, source=src, peaks=n)
if __name__ == "__main__":
    SB = np.load(f"{OB}/imputed_site_bins.npz", allow_pickle=True); BC_, BS_ = SB["BC"].astype(str), SB["BS"]; SB = {k: SB[k] for k in SB.files if k.startswith("impstd|")}
    body = textwrap.dedent(src_p2[i_m:].split("\n", 1)[1]); exec(body[:body.index("with Pool(min(NC, 16)) as p: RS")])
    P2 = np.load(f"{OB}/lists_original_abc_P2.npz", allow_pickle=True); assert (P2["tfs"].astype(str) == np.array(TFS)).all()
    with Pool(min(NC, 12)) as p: RS = p.map(one, [("CTCF", "std"), ("ZNF143", "chip")] + [(t, "impstd") for t in TFS if f"impstd|{t}" in SB], chunksize=1); PK = p.map(regions, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std", "impstd") for t in TFS], chunksize=4)
    for t, s, m, _, _ in RS[:2]: assert (m == P2[f"{s}P2|P"][TFS.index(t)]).all(), t
    print("CTCF raw and ZNF143 ChIP-seq give the saved lists"); L = np.zeros((len(TFS), nG), bool)
    for t, s, m, _, _ in RS[2:]: L[TFS.index(t)] = m
    np.savez_compressed(f"{OB}/lists_original_abc_P2_imputed_unmasked_standard_peaks.npz", tfs=np.array(TFS), genes=np.array(UG), **{"impstdP2|P": L}); pd.DataFrame([x[3] for x in RS[2:]]).to_csv(f"{OB}/counts_original_abc_P2_imputed_unmasked_standard_peaks.tsv", sep="\t", index=False); pd.DataFrame(PK).to_csv(f"{OB}/peaks_used_original_abc_P2.tsv", sep="\t", index=False)
    g = L.sum(1); g = g[g > 0]; tt = np.array([OK[i].sum() for i in range(len(TFS))]); print(f"@@SIZES imputed unmasked, standard peaks, 76 TFs|with a list {len(g)}|median {np.median(g):.0f} ({g.min()}-{g.max()})|{100 * np.median((L.sum(1) / tt)[L.any(1)]):.1f} % of tested"); I_ = [TFS.index(t) for t in CT if L[TFS.index(t)].any()]; g = L[I_].sum(1); print(f"@@SIZES ChIP TFs|{len(g)}|median {np.median(g):.0f} ({g.min()}-{g.max()})"); print("done")
