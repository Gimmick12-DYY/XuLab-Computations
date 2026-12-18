# m84 (SPEC.md, "Added: ChIP-seq, raw, imputed and random genes in one box plot"), step 1: the P2 lists (published ABC, own peaks added as sites, 0.02) for the unmasked imputed peaks, standard and q 0.05, and for every source the number of peaks put in and of peaks in a site with a link.
import textwrap
src_p2 = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_p2_build.py").read(); i_m = src_p2.index('if __name__ == "__main__":\n'); head = src_p2[:i_m]; a_ = '"std": "ours, p 1e-5 and q 1e-2"}'; assert head.count(a_) == 1; b_ = '**{"P|links": int(k.sum()),'; assert head.count(b_) == 1; exec(head.replace(a_, a_[:-1] + ', "impstd": "imputed unmasked, p 1e-5 and q 1e-2", "impq": "imputed unmasked, q 0.05"}').replace(b_, "**pk_count(pc, ps, pe, c, s, e, np.unique(j[k & OK[i][g]])), " + b_))
peaks_raw = peaks_of
def peaks_of(t, src):
    if not src.startswith("imp"): return peaks_raw(t, src)
    b = SB.get((src, t), np.zeros(0, np.int64)); return BC_[b], BS_[b], BS_[b] + 1000
def pk_count(pc, ps, pe, c, s, e, lk):  # peaks put in, overlapping ones merged; those inside an element that links a tested gene
    n = h = 0; on = np.zeros(len(c), bool); on[lk] = True
    for ch in CHS:
        q = np.flatnonzero(pc == ch)
        if not len(q): continue
        q = q[np.argsort(ps[q], kind="stable")]; a = ps[q][np.r_[True, ps[q][1:] >= np.maximum.accumulate(pe[q])[:-1]]]; m = np.flatnonzero(c == ch); m = m[np.argsort(s[m])]; x = m[np.searchsorted(s[m], a, "right") - 1]; assert (e[x] > a).all(); n += len(a); h += int(on[x].sum())
    return dict(peaks=n, peaks_with_a_link=h)
if __name__ == "__main__":\n'); head = src_p2[:i_m]; a_ = '"std": "ours, p 1e-5 and q 1e-2"}'; assert head.count(a_) == 1; b_ = '**{"P|links": int(k.sum()),'; assert head.count(b_) == 1; exec(head.replace(a_, a_[:-1] + ', "impstd": "imputed unmasked, p 1e-5 and q 1e-2", "impq": "imputed unmasked, q 0.05"}').replace(b_, "**pk_count(pc, ps, pe, c, s, e, np.unique(j[k & OK[i][g]])), " + b_))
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
    m_ = open(f"{R}/m46_stage1_imputed/m46_masks.py").read(); ns_ = {}; exec(m_[:m_.index("MAP = chrom_ok")], ns_); MAP_ = ns_["chrom_ok"] & ~ns_["bl"]; z_ = np.load(f"{OB}/imputed_site_bins.npz", allow_pickle=True); BC_, BS_ = z_["BC"].astype(str), z_["BS"]; assert len(MAP_) == len(BC_); SB = {}
    for t in os.listdir(f"{OB}/imputed_sites_signal"):
        if t.endswith(".summits.tsv.gz"):
            D_ = pd.read_csv(f"{OB}/imputed_sites_signal/{t}", sep="\t"); t = t[:-15]
            for n_, K_ in (("impq", D_[D_.q >= -np.log10(.05)]), ("impstd", D_[(D_.p > 5) & (D_.q > 2)])): b = np.unique(K_.bin.values); SB[n_, t] = b[MAP_[b]]
            assert np.array_equal(SB["impstd", t], np.sort(z_[f"impstd|{t}"])), t
    print("imputed peaks of", len({t for _, t in SB}), "TFs, standard ones equal the saved sites", flush=True)
    body = textwrap.dedent(src_p2[i_m:].split("\n", 1)[1]); exec(body[:body.index("with Pool(min(NC, 16)) as p: RS")])
    P2 = np.load(f"{OB}/lists_original_abc_P2.npz", allow_pickle=True); assert (P2["tfs"].astype(str) == np.array(TFS)).all()
    J = [(t, x) for x in ("chip", "std", "own") for t in CT] + [(t, x) for x in ("impstd", "impq") for t in TFS if (x, t) in SB]
    with Pool(min(NC, 16)) as p: RS = p.map(one, J, chunksize=1)
    L = {x: np.zeros((len(TFS), nG), bool) for x in ("impstd", "impq")}
    for t, x, m, _, _ in RS:
        if x in L: L[x][TFS.index(t)] = m
        else: assert (m == P2[f"{x}P2|P"][TFS.index(t)]).all(), (t, x)
    print("ChIP-seq and raw lists of the 19 TFs equal the saved ones"); np.savez_compressed(f"{OB}/lists_original_abc_P2_imputed_unmasked.npz", tfs=np.array(TFS), genes=np.array(UG), **{f"{x}P2|P": v for x, v in L.items()}); pd.DataFrame([x[3] for x in RS]).to_csv(f"{OB}/counts_original_abc_P2_imputed_unmasked.tsv", sep="\t", index=False); print("done")
