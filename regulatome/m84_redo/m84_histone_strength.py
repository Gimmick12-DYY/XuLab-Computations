# m84 (SPEC.md, "Histone marks under the strength rule"), step 2: the rule A lists of every activity version against the knockdowns, all TFs, 10 usable TFs, repressive TFs (up / down).
sA_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_rules_ac.py").read(); exec(sA_[:sA_.index("ALL = np.arange")]); OD = f"{R}/m84_redo/out/histone_variants_strength"; z0 = np.load(f"{OD}/lists.npz", allow_pickle=True); NM = {"own": "Binding-BC", "ac": "Binding x H3K27ac", "me3": "Binding x H3K27me3", "both": "Binding x both marks"}; VS = [v for v in NM if v in z0.files]; assert (z0["tfs"].astype(str) == np.array(TF)).all() and (z0["genes"].astype(str) == M8["genes"].astype(str)).all(); L = {v: z0[v] & OK for v in VS}; assert (L["own"] == ML["own"]["A"]).all()
REP = [t for t in ("EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1") if t in TF]; uR = np.isin(TF, REP); ZS = np.where(OK, np.nan_to_num(M8["Z"]), 0)
G = [("all TFs", ua, T, "|z| >= 2.5"), ("10 broad TFs", BR, T, "|z| >= 2.5"), ("other TFs", ~BR, T, "|z| >= 2.5"), ("10 usable TFs", u10, FD, "FDR 10 %"), ("10 usable TFs", u10, T, "|z| >= 2.5"), ("repressive TFs", uR, T, "|z| >= 2.5")]
PO = pd.DataFrame([dict(model=NM[v], TFs=g, targets=xn, **full(L[v], u, X, 20263700 + 10 * j + m)) for j, (g, u, X, xn) in enumerate(G) for m, v in enumerate(VS)]); PT = pd.concat([per(L[v], np.arange(len(TF)), 20263800 + 100 * m, T).assign(model=NM[v], shared_with_Binding_BC=(L[v] & L["own"]).sum(1)) for m, v in enumerate(VS)], ignore_index=True)
rng = np.random.default_rng(20263900); DF = []
for g, u, X, xn in G:
    i = np.flatnonzero(u); w = i[rng.integers(0, len(i), (2000, len(i)))]; h0, n0 = (L["own"] & X).sum(1), L["own"].sum(1)
    for v in VS[1:]: h, n = (L[v] & X).sum(1), L[v].sum(1); b = 100 * (h[w].sum(1) / np.maximum(n[w].sum(1), 1) - h0[w].sum(1) / np.maximum(n0[w].sum(1), 1)); bh = h[w].sum(1) - h0[w].sum(1); DF.append(dict(TFs=g, targets=xn, model=NM[v], precision_difference=100 * (h[i].sum() / n[i].sum() - h0[i].sum() / n0[i].sum()), low=np.percentile(b, 2.5), high=np.percentile(b, 97.5), hits_difference=int(h[i].sum() - h0[i].sum()), hits_low=np.percentile(bh, 2.5), hits_high=np.percentile(bh, 97.5), TFs_more_hits=int((h[i] > h0[i]).sum()), TFs_fewer_hits=int((h[i] < h0[i]).sum())))
DF = pd.DataFrame(DF); rng = np.random.default_rng(20264000); UD = []; pool = {}; q3 = lambda p: f"{np.median(p):g} ({np.percentile(p, 2.5):g}-{np.percentile(p, 97.5):g})"
for t in REP + ["pooled"]:
    for v in VS:
        if t != "pooled":
            i = TF.index(t) if isinstance(TF, list) else int(np.flatnonzero(np.array(TF) == t)[0]); l = L[v][i]; n = int(l.sum())
            if not n: continue
            o = []
            for s in (1, -1):  # random genes from all tested genes, same expression bins
                Y = T[i] & (s * ZS[i] > 0); sm = np.zeros(ND)
                for b in range(NB): z = BIN[i] == b; k = int((l & z).sum()); x, m = int((z & Y).sum()), int(z.sum()); sm += rng.hypergeometric(x, m - x, k, ND) if k else 0
                o.append((int((l & Y).sum()), sm, int(Y.sum())))
            pool.setdefault(v, []).append((n, o))
        else: n = sum(x[0] for x in pool[v]); o = [(sum(x[1][k][0] for x in pool[v]), sum(x[1][k][1] for x in pool[v]), sum(x[1][k][2] for x in pool[v])) for k in (0, 1)]
        UD.append(dict(TF=t, model=NM[v], list_genes=n, up=o[0][0], down=o[1][0], random_up=q3(o[0][1]), random_down=q3(o[1][1]), all_genes_up=o[0][2], all_genes_down=o[1][2]))
UD = pd.DataFrame(UD); C_ = pd.read_csv(f"{OD}/counts.tsv", sep="\t"); C_ = C_[C_.TF.isin(list(TF))]
for n, D in (("POOLED", PO), ("AGAINST_Binding_BC", DF), ("UPDOWN", UD)): print(f"@@{n}"); print(D.round(3).to_csv(sep="|", index=False))
print("@@SHARED", PT[PT.genes > 0].groupby("model")[["shared_with_Binding_BC", "genes"]].median().to_dict()); print("@@COUNTS sum"); print(C_.sum(numeric_only=True).to_string())
for v in VS: q = PT[(PT.model == NM[v]) & (PT.genes > 0)]; print("above the matched random range", NM[v], list(q.TF[q.hits > q.random_high]), "below", list(q.TF[q.hits < q.random_low]), "of", len(q))
F_ = f"{OD}/binding_times_histone_marks_strength_rule{'' if len(VS) == 4 else '_H3K27ac_only'}.xlsx"; note = pd.DataFrame(dict(note=["Gene lists under rule A: activity x Hi-C contact summed over the elements within 100 kb of the gene start, top 1,000 genes per TF, elements with 5 or more own reads.", "Activity: own reads per million; square root of own x mark; both marks = square root of own x (H3K27ac + factor x H3K27me3), the factor makes the totals of the two marks equal.", "H3K27ac SRX18002015/16; H3K27me3 GSE293622, HEK293T wild type, 2 replicates.", "Random: 1,000 draws from all tested genes of the TF, same expression bins.", "Targets: all-cell Perturb-seq, |z| of 2.5 or more; FDR 10 % targets for the 10 usable TFs.", "against_Binding_BC: TFs drawn with replacement, 2,000 times, 95 % interval."]))
with pd.ExcelWriter(F_, engine="openpyxl") as w:
    for n, D in (("notes", note), ("pooled", PO), ("against_Binding_BC", DF), ("per_TF", PT), ("repressive_TFs_up_down", UD), ("dropped_elements", C_)): D.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[x[0].column_letter], "width", 120 if n == "notes" else 18) for x in ws.columns]
print("done", F_)
