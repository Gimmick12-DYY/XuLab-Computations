# m84 (SPEC.md, "Added: is the shift of the boxes special to the linked genes"). usage: now | contact. Writes nothing.
MS_T = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_contact_rules_boxes.py").read(); exec(MS_T[:MS_T.index("tl = list(TF); ALL")]); MS_I = [list(TF).index(t) for t in o19]
for n, k in (("ChIP-seq", "chip"), ("Raw q 0.05", "own"), ("Imputed q 0.05", "impq")):
    L = P[f"{k}P2|P"] & OK; r = []
    for i in MS_I:
        ok = OK[i] & np.isfinite(F[i]) & np.isfinite(FK[:20, i]).all(0); a, b = np.flatnonzero(L[i] & ok), np.flatnonzero(~L[i] & ok)
        if len(a) < 20 or len(b) < 20: continue
        m = lambda X, g: 100 * (np.median(X[g]) - 1); ka, kb = m(F[i], a), m(F[i], b); ca, cb = (np.array([m(FK[d, i], g) for d in range(20)]) for g in (a, b)); D, C = ka - kb, ca - cb; V, W = cv(F[i, a]) / cv(F[i, b]), np.array([cv(FK[d, i, a]) / cv(FK[d, i, b]) for d in range(20)]); r.append((TF[i], len(a), ka, ca.mean(), not ca.min() <= ka <= ca.max(), kb, cb.mean(), not cb.min() <= kb <= cb.max(), D, C.min(), C.max(), not C.min() <= D <= C.max(), V, np.median(W), V > W.max()))
    r = pd.DataFrame(r, columns="TF genes linked linked_control linked_outside not_linked not_control not_outside difference diff_control_low diff_control_high difference_outside cv_ratio cv_ratio_control cv_above".split()); same = np.sign(r.linked - r.linked_control) == np.sign(r.not_linked - r.not_control)
    print(f"@@MS {n} | TFs {len(r)} | median shift outside the 20 control draws: linked {r.linked_outside.sum()}, not linked {r.not_outside.sum()} | same direction {same.sum()} | size of the shift, middle TF: linked {(r.linked - r.linked_control).abs().median():.2f} %, not linked {(r.not_linked - r.not_control).abs().median():.2f} % | linked against not linked outside control {r.difference_outside.sum()}: {', '.join(r.TF[r.difference_outside])} | CV linked over not linked above all control draws {r.cv_above.sum()}: {', '.join(r.TF[r.cv_above])}"); print(r.round(3).to_csv(sep="|", index=False))
print("done")
