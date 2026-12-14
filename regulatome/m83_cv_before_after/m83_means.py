# m83 (SPEC.md): mean CP10k per TF, all knockdown cells and lane-weighted control cells. Reading and units from m78_stream.py.
s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check/m78_stream.py").read(); s0 = s0[:s0.index("OUT = {}; inf = []")].replace("NS, ND, MINC = 20, 10, 25", "NS, ND, MINC = 1, 10, 25"); exec(s0)
Us = U["all"]; KD, CT, N = {}, {}, []
for k, ix in Us.items():
    q = L[ix].copy(); q.data = np.expm1(q.data); KD[k] = np.asarray(q.mean(0)).ravel()[col]; w = np.bincount(gem[ix], minlength=nf).astype(float); CT[k] = ((w[:, None] * CP).sum(0) / w.sum())[col]; N.append(dict(target=k[0], unit=k[1], TF=AL.get(k[0], k[0]), cells=len(ix)))
kd, ct = tfmat(KD), tfmat(CT); B = f"{R}/m83_cv_before_after/out"; M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); ix = [P79.index(t) for t in M8["tfs"].astype(str)]; kd, ct = kd[ix], ct[ix]; assert np.isfinite(kd[M8["OK"]]).all() and np.isfinite(ct[M8["OK"]]).all()
l = np.log2((kd + .1) / (ct + .1)); ok = M8["OK"] & (np.abs(M8["Z"]) >= 3); print("check: sign of fold change = sign of z at |z| >= 3:", np.mean(np.sign(l[ok]) == np.sign(M8["Z"][ok])))
np.savez_compressed(f"{B}/means_all_cells.npz", tfs=M8["tfs"], genes=UG, kd=kd, control=ct); pd.DataFrame(N).to_csv(f"{B}/units.tsv", sep="\t", index=False); print("done")
