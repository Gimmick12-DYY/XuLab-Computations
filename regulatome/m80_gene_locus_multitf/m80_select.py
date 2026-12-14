# m80 (SPEC.md, Amendments 2-4): candidate genes on the per-TF ABC links (top 1,000 genes per TF) and the all-cell knockdown z; tables of the drawn loci for m80_extract.py / m80_plot.py.
import json, sys
from itertools import combinations
from scipy.stats import hypergeom
exec(open("/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf/m80_common.py").read())
NSHOW, MAXW, MINW, NARC, ALWAYS = 12, 150000, 40000, 8, ["XRCC6", "AP2S1"]
KT, Z = knockdown(); kix = {t: i for i, t in enumerate(KT)}; OKz = np.isfinite(Z); RESP = OKz & (np.abs(np.nan_to_num(Z)) >= 2); assert len(KT) == 77
X_ = pd.read_csv(f"{R}/m84_redo/out/own_top1000/links.tsv.gz", sep="\t"); X_["g"] = X_.gene.map(gi).astype(int); X_["mid"] = (X_.start + X_.end) // 2; assert len(X_) == 143080 and X_.TF.nunique() == 78 and (X_.TSS.values == np.asarray(TSSp)[X_.g.values]).all()
tix = {t: i for i, t in enumerate(TFS79)}; LNK = np.zeros((len(TFS79), NG), bool); LNK[X_.TF.map(tix).values, X_.g.values] = True; LK = np.array([LNK[tix[t]] for t in KT]) & OKz
print("TF-gene pairs, 77 knockdown TFs:", int(LK.sum())); F = np.load(f"{R}/m84_redo/out/own_top1000/features.npz", allow_pickle=True); assert list(F["tfs"].astype(str)) == KT and ((F["FA"][:, :, 0] > 0) == LK).all()
u = OKz & ~LK; print("all TFs x all genes: linked", round(100 * (LK & RESP).sum() / LK.sum(), 2), "% responders; unlinked", round(100 * (u & RESP).sum() / u.sum(), 2), "%")
PAIR = pairs(); P_ = {t: peaks(t) for t in TFS79}; ED = {t: edges(t) for t in TFS79}; GT, ALT, EXO, TSS_ = gtf()
# exonic = element middle in an exon and > 1 kb from any TSS
X_["exonic"] = False
for c, ix in X_.groupby("chrom").groups.items():
    E_ = EXO[EXO.c == c].sort_values("s"); s, e = E_.s.values, np.maximum.accumulate(E_.e.values); T_ = np.sort(TSS_.p[TSS_.c == c].values); p = X_.mid.loc[ix].values
    j = np.searchsorted(s, p, "right") - 1; inn = (j >= 0) & (p < e[np.maximum(j, 0)]); k = np.searchsorted(T_, p); d = np.minimum(np.abs(p - T_[np.clip(k - 1, 0, len(T_) - 1)]), np.abs(p - T_[np.clip(k, 0, len(T_) - 1)])); X_.loc[ix, "exonic"] = inn & (d > 1000)
X_["near"] = np.where(X_.distance <= 75000, X_.own_reads, 0); ex = X_.groupby("g").exonic.mean(); BYG = dict(tuple(X_.groupby("g"))); nl = LNK.sum(0); rows = []
for g in range(NG):
    name = str(UG[g])
    if name not in ALWAYS and (nl[g] < 2 or re.match(r"RP[LS]\d|RPLP|RPSA", name)): continue
    N, K, n = int(OKz[:, g].sum()), int(RESP[:, g].sum()), int(LK[:, g].sum()); rs = np.flatnonzero(LK[:, g] & RESP[:, g]); k = len(rs); unl = 100 * (K - k) / max(N - n, 1); D = BYG[g]
    own = D.groupby("TF").near.sum(); own = own[own > 0]; show = sorted(own.index, key=lambda t: (-own[t], t))[:NSHOW]
    rows.append(dict(gene=name, g=g, n_linked=int(nl[g]), n_linked_with_KD=n, n_linked_resp=k, linked_resp_pct=100 * k / max(n, 1), n_unlinked_with_KD=N - n, n_unlinked_resp=K - k, unlinked_resp_pct=unl, diff_pct=100 * k / max(n, 1) - unl, hyper_p=float(hypergeom.sf(k - 1, N, K, n)), exonic_element_pct=100 * ex[g],
                     resp_z="; ".join(f"{KT[i]} {Z[i, g]:+.2f}" for i in sorted(rs, key=lambda i: -abs(Z[i, g]))), shown=",".join(show), shown_responders=",".join(t for t in show if t in kix and RESP[kix[t], g])))
C = pd.DataFrame(rows).sort_values(["n_linked_resp", "diff_pct", "n_linked", "gene"], ascending=[False, False, False, True]).reset_index(drop=True); C["pass_unlinked"] = C.unlinked_resp_pct <= 10; C["pass_exonic"] = C.exonic_element_pct <= 20; q = C[C.n_linked >= 8]; print("genes with >= 8 linked TFs, not ribosomal:", len(q), "| unlinked <= 10 %:", int(q.pass_unlinked.sum()), "| and exonic <= 20 %:", int((q.pass_unlinked & q.pass_exonic).sum()))

def window_(r, D):
    g = r.g; c, tss = TSSc[g], int(TSSp[g]); G = model(GT, ALT, r.gene, c, tss); gs, ge = (G["s"], G["e"]) if G and G["s"] - 5000 <= tss <= G["e"] + 5000 else (tss, tss)
    Q = D[D.TF.isin(r.shown.split(",")) & (D.own_promoter == 0) & (D.distance <= 145000)]; pos = np.sort(Q.mid.values)
    a, b = min([gs, tss, *pos[:1]]), max([ge, tss, *pos[-1:]]); w = b - a; a, b = a - .05 * w, b + .05 * w
    if b - a < MINW: m = (a + b) / 2; a, b = m - MINW / 2, m + MINW / 2
    if b - a > MAXW:
        st = np.arange(tss - MAXW + 5000, tss - 5000 + 1, 500); n = np.searchsorted(pos, st + MAXW) - np.searchsorted(pos, st); best = st[n == n.max()]; a = best[np.argmin(np.abs(best + MAXW / 2 - tss))]; b = a + MAXW
    return c, int(a), int(b)
def layers(r):
    D = BYG[r.g]; show = r.shown.split(",") if r.shown else []; c, a, b = window_(r, D); arcs = {}
    for t in show:
        E = ED[t]
        if E is not None and len(m := E[(E.c == c) & (E.m1 >= a) & (E.m2 < b)]): arcs[t] = m
    S = D[D.TF.isin(show)]; I = S[(S.mid >= a) & (S.mid < b)]; S1 = I[I.own_promoter == 0].sort_values(["own_reads", "share"], ascending=False).groupby("TF").head(NARC); pr = []; iv = {t: q[["start", "end"]].values for t, q in I.groupby("TF")}
    for x, y in combinations([t for t in show if t in iv], 2):
        v = PAIR.get(tuple(sorted((x, y))))
        if v is None: continue
        at = sorted({int((max(p[0], q[0]) + min(p[1], q[1])) // 2) for p in iv[x] for q in iv[y] if p[0] < q[1] and q[0] < p[1]})
        if at: pr.append(dict(a=x, b=y, kind=v[0], pct=v[1], at=at))
    pr.sort(key=lambda d: (-d["pct"], d["a"], d["b"]))
    return dict(c=c, a=a, b=b, n_stage1_arcs=len(S1), stage1_arc_TFs=S1.TF.nunique(), distal_elements_outside=int((S.own_promoter == 0).sum() - (I.own_promoter == 0).sum()), n_arcs=sum(map(len, arcs.values())), arc_TFs=",".join(arcs), n_pairs=len(pr), drawn_pairs=", ".join(f"{d['a']}-{d['b']} {d['pct']:.3f}" for d in pr[:6])), arcs, pr, S1, I
keep = (C.pass_unlinked & C.pass_exonic & (C.shown_responders != "")) | C.gene.isin(ALWAYS); C = C[keep].reset_index(drop=True); W = [layers(r) for r in C.itertuples()]; C = pd.concat([C, pd.DataFrame([w[0] for w in W])], axis=1)
C["all_layers"] = (C.n_arcs > 0) & (C.n_pairs > 0) & (C.n_stage1_arcs > 0) & (C.shown_responders != ""); ok = C.pass_unlinked & C.pass_exonic & C.all_layers; BAR = next(n for n in range(8, 1, -1) if (ok & (C.n_linked >= n)).sum() >= 3); print("smallest number of linked TFs used:", BAR); C["eligible"] = ok & (C.n_linked >= BAR)
D_ = C[C.eligible]; rk = {g: i + 1 for i, g in enumerate(D_.gene)}; C.insert(0, "rank", C.gene.map(rk)); D_ = C[C.eligible]; pick = list(D_.gene.head(3)); C["drawn"] = C.gene.map(lambda g: "top 3" if g in pick else "carried over" if g in ALWAYS else ""); D_ = C[C.eligible]; print("eligible", len(D_), "picked", pick)
T30 = pd.concat([D_.head(30), C[C.gene.isin(ALWAYS) & ~C.gene.isin(D_.gene.head(30))]]).drop(columns=["g", "all_layers"]); T30.to_csv(f"{O}/candidates_top30.tsv", sep="\t", index=False, float_format="%.4g"); D_.drop(columns="g").to_csv(f"{O}/candidates_all.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 200); s = T30.drop(columns=["resp_z", "shown", "shown_responders", "drawn_pairs", "arc_TFs"]); print(s.round(3).to_string()); print(T30[["gene", "resp_z"]].to_string()); print(T30[["gene", "shown", "shown_responders"]].to_string())

sys.path.append("/work/users/d/y/dyy12/envs/pptx_pydeps"); import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "candidates"
COLS = [("rank", "Rank"), ("gene", "Gene"), ("drawn", "Drawn"), ("n_linked", "Linked TFs (of 78)"), ("n_linked_with_KD", "Linked TFs with knockdown"), ("n_linked_resp", "Linked TFs with |z| >= 2"), ("linked_resp_pct", "Linked responding (%)"), ("n_unlinked_with_KD", "Unlinked TFs with knockdown"), ("n_unlinked_resp", "Unlinked TFs with |z| >= 2"), ("unlinked_resp_pct", "Unlinked responding (%)"), ("hyper_p", "Hypergeometric p (uncorrected)"), ("exonic_element_pct", "Exonic linked elements (%)"), ("resp_z", "Linked responders (z, all cells)"), ("shown", "TFs shown (by own reads at the gene)"), ("shown_responders", "Responders among the shown TFs"), ("n_stage1_arcs", "Stage 1 arcs drawn"), ("n_arcs", "Coordinated binding arcs"), ("n_pairs", "TF pairs at the locus"), ("drawn_pairs", "Pairs drawn (percentile)"), ("window", "Window (hg38)")]
T = T30.copy(); T["window"] = [f"{r.c}:{r.a:,}-{r.b:,}" for r in T.itertuples()]; ws.append([h for _, h in COLS])
for r in T[[c for c, _ in COLS]].itertuples(index=False): ws.append([None if isinstance(v, float) and np.isnan(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (np.integer,)) else v) for v in r])
for c in ws[1]: c.font = Font(name="Arial", bold=True); c.alignment = Alignment(wrap_text=True, vertical="top"); c.fill = PatternFill("solid", fgColor="E8ECEF")
for row in ws.iter_rows(min_row=2):
    for c, (k, _) in zip(row, COLS):
        c.font = Font(name="Arial", bold=bool(row[2].value) and k == "gene"); c.alignment = Alignment(wrap_text=k in ("resp_z", "shown", "drawn_pairs", "shown_responders"), vertical="top")
        if k.endswith("_pct"): c.number_format = "0.0"
        if k == "hyper_p": c.number_format = "0.0000"
for i, (k, _) in enumerate(COLS, 1): ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = {"resp_z": 60, "shown": 45, "drawn_pairs": 45, "shown_responders": 28, "window": 27}.get(k, 13)
ws.freeze_panes = "C2"; wb.save(f"{O}/candidate_genes.xlsx")

PK = []
for r in C[C.drawn != ""].itertuples():
    info, arcs, pr, S1, I = W[r.Index]; show = r.shown.split(","); c, a, b = info["c"], info["a"], info["b"]; tss = int(TSSp[r.g]); a, b = a - 2000, b + 2000; SM = {t: P_[t].p.values[(P_[t].c.values == c) & (P_[t].p.values >= a) & (P_[t].p.values < b)] for t in show}
    M_ = model(GT, ALT, r.gene, c, tss); GD = {**GT, r.gene: M_} if M_ else GT
    best, cur = [], None  # merged linked elements of the shown TFs
    for e in I.sort_values("start").itertuples():
        if cur and e.start < cur["e"]: cur["e"] = max(cur["e"], int(e.end)); cur["tf"].add(e.TF); cur["rd"] += int(e.own_reads)
        else: cur = dict(s=int(e.start), e=int(e.end), tf={e.TF}, rd=int(e.own_reads)); best.append(cur)
    best = max(best, key=lambda q: (len(q["tf"]), q["rd"])); sm = [p for t in show for p in SM[t] if best["s"] <= p < best["e"]]; med = int(np.median(sm)) if sm else (best["s"] + best["e"]) // 2
    PK.append(dict(gene=r.gene, drawn=r.drawn, chrom=c, a=a, b=b, tss=tss, shown=show, z={t: (float(Z[kix[t], r.g]) if t in kix and OKz[kix[t], r.g] else None) for t in show}, links=[dict(tf=e.TF, pos=int(e.mid), share=float(e.share), reads=int(e.own_reads)) for e in S1.itertuples()], summits=[dict(tf=t, pos=int(p)) for t in show for p in SM[t]],
                   arcs=[dict(tf=t, m1=int(x.m1), m2=int(x.m2), co=float(x.coaccess)) for t, m in arcs.items() for x in m.itertuples()], pairs=pr[:6], n_pairs=len(pr), zoom=dict(s=med - 500, e=med + 500, n=len(best["tf"])), genes=[dict(name=n, **{k: q[k] for k in ("strand", "s", "e", "exons", "cds")}) for n, q in GD.items() if q["c"] == c and q["e"] > a and q["s"] < b]))
json.dump(PK, open(f"{O}/picks.json", "w")); print("drawn", [(p["drawn"], p["gene"], f"{p['chrom']}:{p['a']}-{p['b']}", p["zoom"]) for p in PK]); print("done")
