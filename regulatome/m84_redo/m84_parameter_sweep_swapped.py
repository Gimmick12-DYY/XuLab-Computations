# m84 (SPEC.md, "Added: is a ratio above 1 in the sweep tied to the right TF"). usage: w2 | atac | sweep | combination
import sys, os; SS_W = sys.argv[1]; SS_B = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; c_ = open(f"{SS_B}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); import pandas as pd; from multiprocessing import Pool; T0 = T & OK; no = np.array(TF) != "ZNF768"; ua = np.ones(len(TF), bool); SS_D = f"{SS_B}/out/regulome_stage1/parameter_sweep_one_change_at_a_time_dec20"
FS = {"w2": [(None, f"{SS_B}/out/imputed_why/lists_{x}.npz") for x in ("raw", "imp")], "atac": [(None, f"{SS_B}/out/imputed_why/lists_imp_atac.npz")], "sweep": [(s, f"{SS_D}_lists_{s}.npz") for s in ("chip", "own", "impq")], "combination": [(None, f"{SS_D}_lists_combination.npz")]}[SS_W]; LS = []
for s, f in FS:
    Z_ = np.load(f); assert (Z_["tfs"].astype(str) == np.array(TF)).all()
    for k in Z_.files:
        if k in ("tfs", "genes"): continue
        s_, r = (s, k) if s else k.split("|")
        for n, u in (("ChIP TFs", u19 & no if s_ == "impq" else u19), ("all TFs", no if s_ == "impq" else ua)):
            if not (s_ == "chip" and n[0] == "a"): LS.append((s_, r, n, u, Z_[k] & OK))
def one(i): s, r, n, u, L = LS[i]; f = full(L, u, T0, 20440000 + 10 * i); return dict(source=s, row=r, TFs=f"{u.sum()} {n}", **{k: v for k, v in f.items() if np.isscalar(v)})
with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: D = pd.DataFrame(p.map(one, range(len(LS)), chunksize=1))
D.to_csv(f"{SS_B}/out/imputed_why/swapped_{SS_W}.tsv", sep="\t", index=False); print(D.round(4).to_csv(sep="|", index=False)); print("done")
