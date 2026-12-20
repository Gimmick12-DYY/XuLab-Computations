# m84 (SPEC.md, "Added: a Hi-C contact requirement"). usage: build chip | build own | score
import sys; CS_AV = sys.argv[:]; CS_BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; CS_OUT = f"{CS_BD}/out/binding_histone"; CS_R = ("as now", "distance term of the original paper (1 Mb)", "Hi-C only", "Hi-C, at least 1 x expected", "Hi-C, at least 1.5 x expected", "Hi-C, at least 2 x expected")
if CS_AV[1] == "build":
    CS_S = CS_AV[2]; sys.argv = ["x", "build"]; s_ = open(f"{CS_BD}/m84_loop_overlap.py").read(); exec(s_[:s_.index('if LO_W == "facts":')])
    def one(a):
        t, src = a; i = TFS.index(t)
        if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]
        else:
            f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None) if os.path.exists(f) and os.path.getsize(f) else None; P = P[P[8] >= -np.log10(.05)] if P is not None else None; S = [(P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float))] if P is not None and len(P) else None
        E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])) if S else None
        if E is None: return None
        a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e, d = E["g"][k], E["el"][k], E["d"][k]; act = np.sqrt(a * rpm("me3" if t in LO_RP else "ac", E["c"], E["s"], E["e"]))[e]; b = np.floor((E["s"] + E["e"]) / 2 / RES).astype(np.int64)[e] - TS[g] // RES; h = np.nan_to_num(HIC[g, b + HW]).astype(float); oe = h / EXP[np.abs(b)]; ok = E["keep"][k] & OK[i][g]
        w1 = act * E["C"][k]; w2 = act * h * plw(d, GREF, SREF) / plw(d, GAM, SCA); p_ = plw(np.array([1e6]), GAM, SCA)[0]; h0 = np.where(BAD[g], plw(d, GAM, SCA, min_distance=RES), h); w0 = act * (h0 * plw(d, GREF, SREF) / plw(d, GAM, SCA) + p_); F_ = [ok & (w > 0) & (w >= .02 * np.bincount(g, w, nG)[g]) for w in (w1, w0, w2)]; nb = np.abs(b) <= 1; F_ += [F_[2] & (nb | (oe >= x)) for x in (1, 1.5, 2)]; q = F_[0] | F_[1] | F_[2]; return np.column_stack([np.full(q.sum(), i), g[q], E["s"][e[q]], E["e"][e[q]], d[q]] + [f[q] for f in F_]).astype(np.int64), np.where(h[q] > 0, oe[q], -1)
    def shuf(sd):
        G, D, W, ST, H = ARG; rng = np.random.default_rng(sd); o = np.lexsort((rng.random(len(G)), ST)); d2 = np.empty(len(G)); d2[H] = D[o]; mid = TS[G] + np.where(rng.random(len(G)) < .5, -1, 1) * d2; s, e = (mid - W / 2).astype(np.int64), (mid + W / 2).astype(np.int64); z = [on(PP, G, s, e).mean()]
        if sd == 20340000: b = np.floor(mid / RES).astype(np.int64) - TS[G] // RES; h = np.nan_to_num(HIC[G, np.clip(b, -HW, HW) + HW]); z.append(np.where(h > 0, h / EXP[np.abs(b)], -1))
        return z
    setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(23)], float); print("@@PS added term: now at 5, 20, 50, 100 kb", np.round(np.minimum(plw(np.array([5e3, 2e4, 5e4, 1e5]), GAM, SCA), plw(RES, GAM, SCA, RES)), 5), "original paper", round(float(plw(np.array([1e6]), GAM, SCA)[0]), 6)); print("@@EXP", " ".join(f"{5 * k}kb:{v:.5f}" for k, v in enumerate(EXP) if k in (0, 1, 2, 4, 10, 20)), flush=True); assert (EXP > 0).all(); PP = partners(X, 5000)[1:]; JB = [(t, CS_S) for t in (CT if CS_S == "chip" else TFS)]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    RS = [r for r in RS if r is not None]; A, O = np.concatenate([r[0] for r in RS]), np.concatenate([r[1] for r in RS]); out = {}; c19 = np.isin(TFS, CT); ref = np.load(f"{CS_OUT}/lists_best_gene_plus_half_as_strong_{'chip_recalled' if CS_S == 'chip' else 'raw_q0.05'}.npz", allow_pickle=True)["every"]
    ds = lambda o: " ".join(f"{100 * v:.1f}" for v in ((o < 0).mean(), ((o >= 0) & (o < .5)).mean(), ((o >= .5) & (o < 1)).mean(), ((o >= 1) & (o < 1.5)).mean(), ((o >= 1.5) & (o < 2)).mean(), (o >= 2).mean()))
    for n, w in ((("ChIP-seq 19", 1),) if CS_S == "chip" else (("ours 19", 1), ("ours 77", 0))):
        m = c19[A[:, 0]] if w else np.ones(len(A), bool); A1, O1 = A[m], O[m]
        for j, r in enumerate(CS_R):
            u = A1[:, 5 + j] == 1; i, g, s, e, d = A1[u][:, :5].T; far = d > 20000; M_, N_ = np.zeros((len(TFS), nG), bool), np.zeros((len(TFS), nG), bool); M_[i, g] = True; N_[i[~far], g[~far]] = True; out[f"{n}|{j}"], out[f"{n}|{j}|near"] = M_, N_
            if j == 0: assert (M_ == (ref & (c19[:, None] if w else True))).all()
            G, D, W, I = g[far], d[far], (e - s)[far], i[far]; L = on(PP, G, s[far], e[far]); ST = I; ARG = (G, D, W, ST, np.lexsort((np.arange(len(G)), ST)))
            with Pool(min(NC, 20)) as p: Q = p.map(shuf, range(20340000, 20340200), chunksize=5)
            q = np.array([x[0] for x in Q]); print(f"@@M1L {n} | {r} | links {u.sum()} | over 20 kb {far.sum()} | on a loop {L.sum()} = {100 * L.mean():.2f} % | random positions {100 * q.mean():.2f} % | ratio {L.mean() / q.mean():.2f} ({L.mean() / np.percentile(q, 97.5):.2f} to {L.mean() / np.percentile(q, 2.5):.2f})", flush=True)
            if j == 0: of = O1[u][far]; print(f"@@M2 {n} | over 20 kb: no Hi-C value, <0.5, 0.5-1, 1-1.5, 1.5-2, >2 | links {ds(of)} | links on a loop {ds(of[L])} | random positions {ds(Q[0][1])} | median observed over expected: links {np.median(np.maximum(of, 0)):.2f}, on a loop {np.median(np.maximum(of[L], 0)):.2f}, random {np.median(np.maximum(Q[0][1], 0)):.2f}", flush=True)
    np.savez_compressed(f"{CS_OUT}/lists_contact_sweep_{CS_S}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **out)
else:
    c_ = open(f"{CS_BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); T0 = T & OK; n_ = 0
    for src, gs in (("chip", ("ChIP-seq 19",)), ("own", ("ours 19", "ours 77"))):
        CS_Z = np.load(f"{CS_OUT}/lists_contact_sweep_{src}.npz", allow_pickle=True); assert (CS_Z["tfs"].astype(str) == np.array(TF)).all() and (CS_Z["genes"].astype(str) == M8["genes"].astype(str)).all()
        for g_n in gs:
            ID = np.flatnonzero(np.ones(len(TF), bool) if g_n.endswith("77") else u19)
            for j, r in enumerate(CS_R): n_ += 1; L = CS_Z[f"{g_n}|{j}"] & OK; far = (L & ~CS_Z[f"{g_n}|{j}|near"])[ID].sum(); H, S, n = draws(L, ID, T0, 20350000 + 200 * n_); q = np.asarray(S).sum(0); G, K, l, h = n.sum(), T0[ID].sum(), n[n > 0], np.asarray(H).sum(); print(f"@@M1R {g_n} | {r} | lists {len(l)} | median {np.median(l):.0f} ({l.min()} to {l.max()}) | pairs {G} | only beyond 20 kb {100 * far / G:.1f} % | precision {100 * h / G:.2f} ({100 * q.mean() / G:.2f}) | recall {100 * h / K:.1f} ({100 * q.mean() / K:.1f}) | ratio {h / q.mean():.2f} ({h / np.percentile(q, 97.5):.2f} to {h / max(np.percentile(q, 2.5), .5):.2f})", flush=True)
print("done")
