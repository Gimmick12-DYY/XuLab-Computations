# m21_tf_tiers figure: all 79 TFs by tier, evidence lines as a dot matrix, noise-floor d as bars. Diagnostic.
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import glob as _g, matplotlib.font_manager as _fm
for _f in _g.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf"): _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "font.size": 6, "axes.linewidth": .4, "xtick.major.width": .4, "ytick.major.width": .4})
O = "/work/users/d/y/dyy12/XuLab/regulatome/m21_tf_tiers/out"; T = pd.read_csv(f"{O}/tf_evidence_table.tsv", sep="\t")
ORDER = ["Tier 1", "Tier 2", "Tier 3 (tested, none met)", "Tier 3 (not testable: noise floor only, not met)"]; SHORT = {ORDER[0]: "Tier 1", ORDER[1]: "Tier 2", ORDER[2]: "Tier 3\ntested, none met", ORDER[3]: "Tier 3\nnot testable"}
COL = {ORDER[0]: "#1B7837", ORDER[1]: "#7FBF7B", ORDER[2]: "#BABABA", ORDER[3]: "#E0E0E0"}
T["tk"] = T.tier.map({t: i for i, t in enumerate(ORDER)}); T = T.sort_values(["tk", "n_lines_met", "noise_floor_d"], ascending=[True, False, False]).reset_index(drop=True); n = len(T); x = np.arange(n)
ROWS = [("noise floor\nd >= 0.04", "line1_d_ge_0.04", T.noise_floor_d.notna()), ("own motif\n(held-out or enrichment)", "line2_motif", T.line2_testable), ("bulk ChIP\ntop 10 of 79", "line3_chip", T.line3_testable),
        ("strong knockdown\n(m16)", "strong_phenotype", T.kd_status.notna()), ("function supported\n(list vs responders)", "function_supported", T.B2xP1_OR.notna() | T.B1xP4_OR.notna())]
MM = 1 / 25.4; fig = plt.figure(figsize=(180 * MM, 82 * MM))
ax0 = fig.add_axes([.15, .62, .82, .26]); ax1 = fig.add_axes([.15, .22, .82, .38], sharex=ax0)
d = T.noise_floor_d.values; ax0.bar(x, d, width=.75, color=[COL[t] for t in T.tier], lw=0); ax0.axhline(.04, color="k", lw=.5, ls="--"); ax0.text(n - .5, .045, "d = 0.04", ha="right", va="bottom", fontsize=5)
ax0.set_ylabel("noise-floor\nspecificity d"); ax0.spines[["top", "right"]].set_visible(False); ax0.tick_params(axis="x", bottom=False, labelbottom=False); ax0.set_xlim(-.7, n - .3)
for k, (lab, col, testable) in enumerate(ROWS):
    y = len(ROWS) - 1 - k; met = T[col].fillna(False).astype(bool).values; tst = testable.values
    ax1.scatter(x[met], np.full(met.sum(), y), s=14, c="k", lw=0); ax1.scatter(x[tst & ~met], np.full((tst & ~met).sum(), y), s=14, facecolors="white", edgecolors="#555555", lw=.5)
    ax1.scatter(x[~tst], np.full((~tst).sum(), y), s=3, c="#D0D0D0", marker="_", lw=.6)
ax1.set_yticks(range(len(ROWS))); ax1.set_yticklabels([r[0] for r in ROWS][::-1]); ax1.set_ylim(-.6, len(ROWS) - .4); ax1.axhline(1.5, color="#999999", lw=.4)
ax1.set_xticks(x); ax1.set_xticklabels(T.tf, rotation=90, fontsize=4.8); ax1.spines[["top", "right"]].set_visible(False)
for t in ORDER:
    ix = np.flatnonzero(T.tier.values == t)
    if not len(ix): continue
    for a in (ax0, ax1): a.axvspan(ix[0] - .5, ix[-1] + .5, color=COL[t], alpha=.12, lw=0, zorder=0)
    ax0.text((ix[0] + ix[-1]) / 2, ax0.get_ylim()[1] * 1.02, f"{SHORT[t]} (n = {len(ix)})", ha="center", va="bottom", fontsize=6, fontweight="bold" if t == ORDER[0] else "normal")
ax1.text(-.115, 1.0, "binding\nspecificity\nlines", transform=ax1.transAxes, ha="center", va="top", fontsize=5, color="#555555"); ax1.text(-.115, .3, "knockdown", transform=ax1.transAxes, ha="center", va="top", fontsize=5, color="#555555")
fig.text(.15, .015, "filled = met; open = tested, not met; dash = not testable (no motif / no local ChIP / no knockdown). Tier 1 = >= 2 binding lines, Tier 2 = 1, Tier 3 = none. Diagnostic; HEK293T.", fontsize=5)
for ext in ("png", "svg"): fig.savefig(f"{O}/fig_tf_tiers.{ext}", dpi=300)
