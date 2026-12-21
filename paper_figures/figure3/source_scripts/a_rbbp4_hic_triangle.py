"""Fig 3 panel a inset: a real RBBP4 higher-order coordinated binding module on wild-type HEK293T Hi-C.
Module chosen with MODULE= (default C00261, chr11:62.59-62.86 Mb; candidates listed in MODS; results/RBBP4_sweep_k50_i10000_s555/cliques.tsv);
all three module edges sit on Peakachu 0.7 loops (+-30 kb; RBBP4_clique_edges_as_loops.0.7.tsv). Hi-C: GSE216399 WT, 10 kb,
ICE-balanced (mcool), observed/expected (per-diagonal mean over +-5 Mb), log2 clipped 0-2, white->red ramp, rotated 45 degrees; the three anchor-pair pixels circled; module elements and module
edges (yellow, as in panel c) drawn under the triangle. Writes a_rbbp4_hic_triangle.png (600 dpi) for embedding in a_schematic.py.
  python scripts/a_rbbp4_hic_triangle.py <outdir>   (hic env)"""
import glob, sys
from pathlib import Path
import numpy as np, cooler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
for f in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 6})
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
C = cooler.Cooler("/work/users/d/y/dyy12/XuLab/hic/work_wt293t/coolers-hg38/HEK293TWT-MboI-R1-filtered.mcool::resolutions/10000")
import os
MODS = {"C00269": ("chr16", [(30194541, 30194873), (30445309, 30445974), (30633978, 30634794)]),
        "C00261": ("chr11", [(62593653, 62593821), (62705849, 62706487), (62855747, 62856342)]),
        "C00216": ("chr3", [(184185482, 184186239), (184229432, 184229906), (184335785, 184336308)]),
        "C00355": ("chr2", [(27071502, 27071987), (27211691, 27212100), (27279839, 27280122)]),
        "C00343": ("chr11", [(65615037, 65615804), (65780890, 65781334), (65859329, 65859739)]),
        "C00057": ("chr1", [(155084785, 155085291), (155208474, 155208893), (155308050, 155308950)]),
        "C00242": ("chr1", [(156719881, 156720045), (156868781, 156869003), (156892353, 156892568)])}
MODID = os.environ.get("MODULE", "C00261"); CH, PK = MODS[MODID]; RES = 10_000
MID = [(a + b) / 2 for a, b in PK]; pad = max(80_000, int((MID[-1] - MID[0]) * 0.35)); LO = int((MID[0] - pad) // RES * RES); HI = int((MID[-1] + pad) // RES * RES)
M = C.matrix(balance=True).fetch(f"{CH}:{LO}-{HI}"); n = M.shape[0]
# observed / expected: expected = mean balanced contact per diagonal over +-5 Mb around the window (distance normalisation)
W0 = C.matrix(balance=True).fetch(f"{CH}:{max(0, LO - 5_000_000)}-{HI + 5_000_000}"); E = np.array([np.nanmean(np.diagonal(W0, d)) for d in range(n)])
OE = M / E[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
OE = (OE + np.roll(np.roll(OE, 1, 0), 1, 1) * 0 + 0)   # (no smoothing)
Z = np.log2(np.nan_to_num(OE, nan=1.0) + 1e-3)
ymax_bins = n; XX, YY = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
Zm = np.ma.masked_where(np.tril(np.ones_like(Z), -1) > 0, Z)
cm = LinearSegmentedColormap.from_list("hic", ["#FFFFFF", "#FCD5C5", "#F08A70", "#C6372B", "#7A0F14"])
MM = 1 / 25.4; fig = plt.figure(figsize=(52 * MM, 30 * MM)); ax = fig.add_axes([0, 0.22, 1, 0.78])
ax.pcolormesh((XX + YY) / 2, (YY - XX) / 2, Zm, cmap=cm, vmin=0, vmax=float(os.environ.get("VMAX", 2.0)),
              shading="flat", rasterized=True)
ax.set_xlim(0, n); ax.set_ylim(0, n / 2 * 0.95); ax.set_aspect("equal"); ax.set_axis_off()
b = [(m - LO) / RES for m in MID]
for i in range(3):
    for j in range(i + 1, 3):
        x, y = (b[i] + b[j]) / 2, (b[j] - b[i]) / 2; ax.add_patch(plt.Circle((x, y), 1.6, fill=False, ec="#1A1A1A", lw=0.7))
gx = fig.add_axes([0, 0.0, 1, 0.22]); gx.set_xlim(0, n); gx.set_ylim(-1, 1); gx.set_axis_off()
gx.plot([0, n], [0.55, 0.55], color="#9E9E9E", lw=0.8, solid_capstyle="round")
for i in range(3):
    for j in range(i + 1, 3):
        t = np.linspace(0, 1, 40); x = b[i] + (b[j] - b[i]) * t; gx.plot(x, 0.55 - (0.25 + 0.55 * (b[j] - b[i]) / n) * np.sin(np.pi * t), color="#E8B000", lw=1.0)
for x in b: gx.add_patch(plt.Rectangle((x - 1.2, 0.35), 2.4, 0.4, color="#E8B000", lw=0, zorder=3))
fig.savefig(OUT / os.environ.get("OUTNAME", "a_rbbp4_hic_triangle.png"), dpi=600, transparent=True); print("bins", n, "pixels", [(round(b[i]), round(b[j])) for i in range(3) for j in range(i + 1, 3)])
