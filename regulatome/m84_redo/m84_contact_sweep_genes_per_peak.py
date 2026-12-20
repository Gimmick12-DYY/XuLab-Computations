# m84 (SPEC.md, "genes per linking peak for the contact rows"). usage: chip | own. Writes nothing.
import sys; GP_S = sys.argv[1]; sys.argv = ["x", "build", GP_S]
GP_T = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_contact_sweep.py").read()
GP_MORE = '''
    GP_CH = pd.factorize(np.asarray(CH).astype(str))[0]
    for n, w in ((("ChIP-seq 19", 1),) if CS_S == "chip" else (("ours 19", 1), ("ours 77", 0))):
        A1 = A[c19[A[:, 0]]] if w else A
        for j, r in enumerate(CS_R):
            u = A1[A1[:, 5 + j] == 1]; M_ = np.zeros((len(TFS), nG), bool); M_[u[:, 0], u[:, 1]] = True
            if j == 0: assert (M_ == (ref & (c19[:, None] if w else True))).all()
            k = pd.DataFrame(dict(t=u[:, 0], c=GP_CH[u[:, 1]], s=u[:, 2], e=u[:, 3], g=u[:, 1])).groupby(["t", "c", "s", "e"]).g.nunique()
            print(f"@@N2 {n} | {r} | links {len(u)} | pairs {M_.sum()} | linking peaks {len(k)} | 2 or more genes {100 * (k >= 2).mean():.1f} % | 3 or more {100 * (k >= 3).mean():.1f} %", flush=True)
'''
exec(compile(GP_T[:GP_T.index("    ds = lambda o")] + GP_MORE, "gp", "exec"))
