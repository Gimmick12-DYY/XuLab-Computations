# m84 (SPEC.md, "Added: one gene per peak on our data"). usage: build raw | build imp | score ours | score imputed | score chip
import sys; AV = sys.argv[:]; WH, MD = AV[1], AV[2]; BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; RP_ = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; RULE_ = "hard 100 kb, share 0.02"
if WH == "build":
    sys.argv = ["x", MD]; s_ = open(f"{BD}/m84_link_strength_floor.py").read(); s_ = s_[:s_.index('\nif __name__ == "__main__":') + 1]; a_ = "w[q].astype(np.float32), hard)"; assert s_.count(a_) == 1; exec(s_.replace(a_, "w[q], e[q], hard)"))
    def one(a):
        t, s, o = job(a); R_ = dict(TF=t, source=s); E, B, F1, F2 = (np.zeros(nG, bool) for _ in range(4))
        if o is None: return R_, E, B, F1, F2
        _, g, d, w, e, h = o["me3" if t in RP_ else "ac"]; g, d, w, e = g[h], d[h], w[h], e[h]; k = np.lexsort((d, -w, e)); g, d, e = g[k], d[k], e[k]; b = np.r_[True, e[1:] != e[:-1]] if len(e) else np.zeros(0, bool); E[g] = True; B[g[b]] = True; F1[g[d <= 20000]] = True; F2[g[b & (d <= 20000)]] = True; n = np.bincount(e); n = n[n > 0]; R_.update({f"peaks_with_{j}_genes": int((n == j).sum()) for j in range(1, 10)}, peaks_with_10_or_more_genes=int((n >= 10).sum()), links=len(g), linking_peaks=int(b.sum())); return R_, E, B, F1, F2
    setup(); MK = {m: marks(f) for m, f in FM.items()}; SS = ("chip", "own") if MD == "raw" else ("impq",); JB = [(t, s) for s in SS for t in (CT if s == "chip" else TFS)]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    Z = np.load(f"{OB}/lists_link_strength_six_{MD}.npz", allow_pickle=True); out = {f"{s}|{k}": np.zeros((len(TFS), nG), bool) for s in SS for k in ("every", "one", "every_near", "one_near")}
    for (t, s), (_, *L) in zip(JB, RS):
        i = TFS.index(t); assert (L[0] == Z[f"{s}|{'me3' if t in RP_ else 'ac'}|{RULE_}"][i]).all(), (t, s)
        for k, l in zip(("every", "one", "every_near", "one_near"), L): out[f"{s}|{k}"][i] = l
    np.savez_compressed(f"{OB}/lists_one_gene_per_peak_{MD}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **out); pd.DataFrame([r[0] for r in RS]).fillna(0).to_csv(f"{OB}/one_gene_per_peak_counts_{MD}.tsv", sep="\t", index=False); print("every-gene lists equal the saved ones", len(JB))
else:
    c_ = open(f"{BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); OB = f"{R}/m84_redo/out/binding_histone"; s, md = {"chip": ("chip", "raw"), "ours": ("own", "raw"), "imputed": ("impq", "imp")}[MD]; Z = np.load(f"{OB}/lists_one_gene_per_peak_{md}.npz", allow_pickle=True); assert (Z["tfs"].astype(str) == np.array(TF)).all() and (Z["genes"].astype(str) == M8["genes"].astype(str)).all(); C = pd.read_csv(f"{OB}/one_gene_per_peak_counts_{md}.tsv", sep="\t"); C = C[C.source == s].set_index("TF"); no = np.array(TF) != "ZNF768"; T0 = T & OK; rg = lambda h, q: f"{h / q.mean():.3f} ({h / np.percentile(q, 97.5):.3f} to {h / max(np.percentile(q, 2.5), .5):.3f})"; n_ = 0
    for g, u in (("ChIP TFs", u19), ("all TFs", np.ones(len(TF), bool))):
        if s == "chip" and g == "all TFs": continue
        u = u & no if s == "impq" else u; ID = np.flatnonzero(u); tg = OK[ID].any(0); c = C.reindex([TF[i] for i in ID]).fillna(0).sum(numeric_only=True); pk = np.array([c[f"peaks_with_{j}_genes"] for j in range(1, 10)] + [c["peaks_with_10_or_more_genes"]]); md_ = int(np.searchsorted(np.cumsum(pk), pk.sum() / 2) + 1)
        for k in ("every", "one"):
            n_ += 1; L = Z[f"{s}|{k}"] & OK; far = L & ~Z[f"{s}|{k}_near"]; H, S, n = draws(L, ID, T0, 20305000 + 200 * n_ + (s == "impq") * 5000); q = S.sum(0); G, K = n.sum(), T0[ID].sum(); f = full(L, u, T0, 20305100 + n_); H2, S2, n2 = draws(far, ID, T0, 20305150 + 200 * n_); l = n[n > 0]; pg = L[ID].sum(0)[tg]; hf = len(ID) / 2
            print(f"@@F {MD} | {len(ID)} {g} | {k} gene per peak | lists {len(l)} | median {np.median(l):.0f} ({l.min()} to {l.max()}) | pairs {G} = {100 * G / OK[ID].sum():.1f} % of tested | hits {H.sum()} | only beyond 20 kb {100 * far[ID].sum() / G:.1f} %, ratio {rg(H2.sum(), S2.sum(0))} | precision {100 * H.sum() / G:.2f} ({100 * q.mean() / G:.2f}) | recall {100 * H.sum() / K:.1f} ({100 * q.mean() / K:.1f}) | ratio {rg(H.sum(), q)} | own over swapped {f['own_over_swapped']:.3f} p {f['swap_p']:.4f}")
            print(f"@@F3 {MD} | {len(ID)} {g} | {k} | TFs per gene median {np.median(pg):.0f} mean {pg.mean():.1f} | genes with more than half of the TFs {100 * (pg > hf).mean():.1f} %" + (f" | genes per peak median {md_}, mean {c['links'] / c['linking_peaks']:.2f}, 2 or more {100 * pk[1:].sum() / pk.sum():.1f} %, 4 or more {100 * pk[3:].sum() / pk.sum():.1f} %, linking peaks {int(c['linking_peaks'])}" if k == "every" else " | genes per peak 1"), flush=True)
print("done")
