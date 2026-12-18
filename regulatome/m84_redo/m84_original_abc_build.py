# m84 (SPEC.md, "Added: the TF in the original ABC design, two versions"): P = published ABC links, TF peaks pick the elements; T = sqrt(TF reads x mark reads) over all candidate elements.
src_sb = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(src_sb[:src_sb.index("def lists(")]); src_hb = open(f"{R}/m84_redo/m84_histone_build.py").read(); exec(src_hb[src_hb.index("def marks(f):"):src_hb.index("def elements(t):")])
OB = f"{R}/m84_redo/out/binding_histone"; FM = {"ac": f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", "me3": f"{R}/m84_redo/out/histone_variants/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"}; CU = (.02, .05, .1, .2, .5)
RD = {t: x[0] for t, x in GA_.items()}; RD["SETDB1"] = [f"{DA}/SETDB1_HEK293.bam"]
def overlap(c, s, e):  # candidate elements touched by a peak interval
    n = np.zeros(len(EL), bool)
    for ch in CHS:
        i = np.flatnonzero(ec == ch); q = c == ch
        if len(i) and q.any(): n[i] = np.searchsorted(np.sort(s[q]), ee[i], "left") > np.searchsorted(np.sort(e[q]), es[i], "right")
    return n
def read(f, kd=None, lim=None):
    D = pd.read_csv(f, sep="\t", header=None)
    if lim is not None: D = D[(D[7] > 5) & (D[8] > 2)] if lim == "std" else D[D[8] >= -np.log10(.05)]
    return D[0].astype(str).values, D[1].values, D[2].values
def picks(a_):
    t, src = a_; i = TFS.index(t)
    if src == "chip": fs = [GA_[t][1]] if t in GA_ else GB_[t][0]; P = [read(f) for f in fs]
    else: f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = [read(f, lim=src)] if os.path.exists(f) and os.path.getsize(f) else []
    b = np.zeros(len(EL), bool)
    for x in P: b |= overlap(*x)
    k = b[Le]; m = np.zeros(nG, bool); m[Lg[k]] = True; m &= OK[i]; return t, f"{src}P", {"P": m}, dict(TF=t, source=f"{src}P", peaks=sum(len(x[0]) for x in P), elements=len(EL), elements_with_signal=int(b.sum()), **{"P|links": int(k.sum()), "P|genes": int(m.sum()), "P|elements_dropped": 0, "P|binding_only_links_dropped": 0}), []
def peaks_of(t, src):
    if src == "chip": P = [read(f) for f in ([GA_[t][1]] if t in GA_ else GB_[t][0])]
    else: f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = [read(f, lim=src)] if os.path.exists(f) and os.path.getsize(f) else []
    return tuple(np.concatenate([x[k] for x in P]) for k in range(3)) if P else (np.array([], str), np.array([], np.int64), np.array([], np.int64))
def union(c, s, e):  # candidate elements and peaks, overlapping ones merged
    pr_ = np.r_[EL["class"].values == "promoter", np.zeros(len(c), bool)]; c, s, e = np.r_[ec, c], np.r_[es, s], np.r_[ee, e]; C_, S_, E_, P_ = [], [], [], []
    for ch in CHS:
        q = np.flatnonzero(c == ch); q = q[np.argsort(s[q], kind="stable")]; a, b = s[q], np.maximum.accumulate(e[q]); i = np.flatnonzero(np.r_[True, a[1:] >= b[:-1]]); C_.append(np.repeat(ch, len(i))); S_.append(a[i]); E_.append(b[np.r_[i[1:] - 1, len(b) - 1]]); P_.append(np.logical_or.reduceat(pr_[q], i))
    return tuple(map(np.concatenate, (C_, S_, E_, P_)))
def frame(c, s, e, pr_):
    g, j, d, h_ = pairs(c, (s + e) / 2); d = np.abs(d); sl = pr_[j] & (s[j] - 500 < TS[g]) & (e[j] + 500 > TS[g]); return g, j, d, contact(g, d, h_), sl, sl | ~pr_[j]
def act_(a_):
    t, src, ps_ = a_; i = TFS.index(t); ec, es, ee, MR, (gg_, ge, gd, GC, gs, gk) = FR0
    if ps_: ec, es, ee, pr_ = union(*peaks_of(t, ps_)); gg_, ge, gd, GC, gs, gk = frame(ec, es, ee, pr_); MR = {v: rpm(v, ec, es, ee) for v in MK}
    if src == "chip": z_ = np.load(f"{OB}/chip_read_starts/{t}.npz"); X = {ch: z_[ch] for ch in CHS}; n = sum(len(v) for v in X.values())
    else: X, n = ends(f"{FR}/TF.{t}.bed.gz")
    r = cnt(X, ec, es, ee); a = r / n * 1e6; o, rows, T_ = {}, [], OK[i]; q = dict(TF=t, source=f"{ps_ or src}T{'2' if ps_ else ''}", reads=n, elements=len(ec), elements_with_signal=int((r > 0).sum()))
    for v in ("ac", "me3"):
        ac = np.sqrt(a * MR[v]); w = ac[ge] * GC; S = np.bincount(gg_, w, nG); sh = w / np.where(S[gg_] > 0, S[gg_], 1); cand = gk & (w > 0); k = cand & (sh >= .02); m = np.zeros(nG, bool); m[gg_[k]] = True; o[v] = m & T_
        ne = np.bincount(gg_, w > 0, nG)[T_]; top = np.zeros(nG); np.maximum.at(top, gg_[cand], sh[cand]); tt = top[T_]; j = np.flatnonzero(k & T_[gg_]); j = j[np.lexsort((-sh[j], gg_[j]))]; b = j[np.r_[True, gg_[j][1:] != gg_[j][:-1]]] if len(j) else j; d, z = gd[b], max(len(b), 1); qq = np.percentile(ne, (25, 50, 75))
        rows.append(dict(TF=t, source="ChIP-seq reads" if src == "chip" else "our reads", added_peaks={"": "none", "chip": "ChIP-seq peaks", "own": "q 0.05 peaks", "std": "standard peaks"}[ps_], elements=len(ec), version=f"{'T2' if ps_ else 'T'}, x {'H3K27ac' if v == 'ac' else 'H3K27me3'}", reads=n, median_reads_per_element=float(np.median(r)), tested=int(T_.sum()), linked_genes=len(b), elements_per_gene_Q1=qq[0], elements_per_gene_median=qq[1], elements_per_gene_Q3=qq[2], links_per_linked_gene=len(j) / z, best_share_median=np.median(tt), **{f"best_share_{x}_pct": 100 * (tt >= x).mean() for x in CU}, best_link_own_promoter_pct=100 * gs[b].sum() / z, best_link_under_1kb_pct=100 * (d < 1e3).sum() / z, best_link_1_to_100kb_pct=100 * ((d >= 1e3) & (d <= 1e5)).sum() / z, best_link_over_100kb_pct=100 * (d > 1e5).sum() / z))
        q.update({f"{v}|links": int(k.sum()), f"{v}|genes": int(o[v].sum()), f"{v}|elements_dropped": int(((r > 0) & (ac == 0)).sum()), f"{v}|binding_only_links_dropped": 0})
    print(t, src, ps_, n, "reads", flush=True); return t, f"{ps_ or src}T{'2' if ps_ else ''}", o, q, rows
if __name__ == "__main__":
    setup(); assert len(EL) == 142706
    ec, es, ee = EL.chr.values.astype(str), EL.start.values, EL.end.values; F_ = frame(ec, es, ee, EL["class"].values == "promoter"); gg_, ge, gd, GC, gs, gk = F_
    w = EL.activity_base.values[ge] * GC; S = np.bincount(gg_, w, nG); raw = w / S[gg_]; sh = np.where(gs, 1., raw); LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score"]); LX = LX[LX.TargetGene.isin(gi)]; key = Lg.astype(np.int64) * len(EL) + Le; mine = gg_.astype(np.int64) * len(EL) + ge; o = np.argsort(mine); j = np.searchsorted(mine[o], key); assert (mine[o][j] == key).all(); df = np.abs(sh[o][j] - LX["ABC.Score"].values).max(); km = gk & (sh >= .02); print(f"check m2c: links in file {len(np.unique(key))}, mine {int(km.sum())}, not in file {int((~np.isin(mine[km], key)).sum())}, largest score difference {df:.1e}", flush=True); assert df < .001 and km.sum() == len(np.unique(key))
    g0 = np.bincount(gg_, gk & (raw >= .02), nG) > 0; print(f"@@REF ATAC x H3K27ac: median elements per gene {np.median(np.bincount(gg_, w > 0, nG)):.0f}, genes with an element at 0.02 or more {100 * g0.mean():.1f} %, links per gene {km.sum() / nG:.2f}")
    MK = {m: marks(f) for m, f in FM.items()}; MR = {v: rpm(v, ec, es, ee) for v in MK}; print("H3K27ac against the m2c column, correlation", round(np.corrcoef(MR["ac"], EL["H3K27ac.RPM"].values)[0, 1], 5), flush=True); FR0 = (ec, es, ee, MR, F_)
    with Pool(min(NC, 16)) as p: RS = p.map(picks, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std") for t in TFS], chunksize=4) + p.map(act_, [(t, "chip", x) for t in RD for x in ("", "chip")] + [(t, "own", x) for t in TFS for x in ("", "own", "std")], chunksize=1)
    L_ = {k: np.zeros((len(TFS), nG), bool) for k in ("chipP|P", "ownP|P", "stdP|P", *(f"{a}|{v}" for a in ("chipT", "ownT", "chipT2", "ownT2", "stdT2") for v in ("ac", "me3")))}
    for t, s, o, _, _ in RS:
        for v, m in o.items(): L_[f"{s}|{v}"][TFS.index(t)] = m
    pd.DataFrame([x[3] for x in RS]).to_csv(f"{OB}/counts_original_abc.tsv", sep="\t", index=False); D = pd.DataFrame([r for x in RS for r in x[4]]); D.to_csv(f"{OB}/share_check_original_abc.tsv", sep="\t", index=False); num = [c for c in D.columns if c not in ("TF", "source", "added_peaks", "version")]; RP_ = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; PO = []
    for n, s, v, ts in (("7 ChIP TFs with reads", "ChIP-seq reads", "ac", list(RD)), ("7 ChIP TFs with reads", "our reads", "ac", list(RD)), ("19 ChIP TFs", "our reads", "ac", CT), ("77 TFs", "our reads", "ac", TFS), ("7 repressive TFs", "our reads", "ac", RP_), ("7 repressive TFs", "our reads", "me3", RP_)):
        for k in ("none", "ChIP-seq peaks", "q 0.05 peaks", "standard peaks"):
            q = D[(D.source == s) & (D.added_peaks == k) & D.version.str.endswith(v) & D.TF.isin(ts)]
            if len(q): PO.append(dict(TFs=n, source=s, added_peaks=k, version=q.version.iloc[0], **q[num].median()))
    PO = pd.DataFrame(PO); PO.to_csv(f"{OB}/share_check_original_abc_pooled.tsv", sep="\t", index=False)
    print("@@SHARE"); print(PO.round(3).T.to_csv(sep="|", header=False)); print("@@SHARETF"); print(D[D.version.str.endswith("ac") & D.TF.isin(CT)][["TF", "source", "added_peaks", "reads", "median_reads_per_element", "linked_genes", "elements_per_gene_median", "best_share_median", "best_share_0.02_pct", "best_link_own_promoter_pct", "best_link_over_100kb_pct"]].round(3).to_csv(sep="|", index=False)); np.savez_compressed(f"{OB}/lists_original_abc.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); print("done")
