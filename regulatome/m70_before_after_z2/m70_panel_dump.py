# m70 helper: write draw-0 panel data (control, knockdown log2(CP10k + 1), class) for NRF1 and HOXB8 as text.
# m70 (SPEC.md): before / after knockdown plot at |z| >= 2, linked vs expression-matched random genes.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; TFS = list(TFS); NT = len(TFS)
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m70_before_after_z2"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
UPC, DNC, GRY, INK = "#C8553D", "#3B6FB6", "#9A9A9A", "#1A1A1A"
KD_, NC_ = {}, {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); b = np.full(NGn, np.nan); a[mc] = FU["kd_cp10k"][k][ci]; b[mc] = FU["ntc_cp10k"][k][ci]; KD_.setdefault(t, []).append(a); NC_.setdefault(t, []).append(b)
KD = np.vstack([np.mean(KD_[t], 0) for t in TFS]); NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); assert np.isfinite(KD[OK]).all() and np.isfinite(NC[OK]).all()
Zr = np.nan_to_num(Z); Zr[~OK] = 0; UP = OK & (Zr >= 2); DN = OK & (Zr <= -2); assert int((UP | DN).sum()) == 63954
L = CUR & OK; WL = np.flatnonzero(L.sum(1) > 0); assert len(WL) == 56
prec = (L & (UP | DN)).sum(1) / np.maximum(L.sum(1), 1) * 100; med = np.median(prec[WL]); MEDTF = TFS[sorted(WL, key=lambda i: (abs(prec[i] - med), TFS[i]))[0]]
EX = ["NRF1", "E4F1", "DNMT1", "CTCF", "HOXB8", MEDTF]; print("median-precision TF", MEDTF, round(med, 3), flush=True)
ND = 1000
def draw(rng, need, pools_by_dec):
    used = set(); out = []
    avail = {d: list(rng.permutation(p)) for d, p in pools_by_dec.items()}
    for d, c in need.items():
        got = 0; k = 0
        while got < c:
            for dd in ([d] if k == 0 else [d - k, d + k]):
                while got < c and avail.get(dd):
                    out.append(avail[dd].pop()); got += 1
            k += 1
            if k > 10: break
    return np.array(out, int)

for t in ("NRF1", "HOXB8"):
    i = TFS.index(t); rng = np.random.default_rng(20261211 + int(i)); ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(L[i]); nl = np.setdiff1d(ok, lk)
    dec = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values; dg = np.full(NGn, -1); dg[ok] = dec
    assert len(lk) <= len(nl); need = pd.Series(dg[lk]).value_counts().sort_index(); pools = {d: nl[dg[nl] == d] for d in range(10)}
    d0 = draw(rng, need.to_dict(), pools)
    for name, g in (("LINKED", lk), ("RANDOM", d0)):
        a = np.log2(NC[i, g] + 1); b = np.log2(KD[i, g] + 1); c = np.where(UP[i, g], "U", np.where(DN[i, g], "D", "N"))
        open(f"{O}/panel_data_{t}_{name}.txt", "w").write(";".join(f"{x:.2f},{y:.2f},{z}" for x, y, z in zip(a, b, c)))
        print(t, name, len(g), (c == "U").sum(), (c == "D").sum(), flush=True)
