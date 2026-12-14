# m77 amendment 1 (SPEC.md): binding of all 79 panel TFs at every gene, gene-level ATAC / ChromHMM, candidate partners, coordinated-binding links.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])  # UG, gi, NG, rule_abc, window, cicero, V, NB, X
XL = "/work/users/d/y/dyy12/XuLab"; O = f"{R}/m77_tf_specific_model/out"; FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"
P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; assert len(P79) == 79
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); assert (F["genes"].astype(str) == np.array(UG).astype(str)).all(); OK = F["OK"]; LINK = (F["FA"][:, :, 0] > 0) & OK
GL_ = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss"]).drop_duplicates("name", keep="last").set_index("name").reindex(UG); CH = GL_.chr.values.astype(str); TS = GL_.tss.values.astype(np.int64); NGn = len(UG)
def near(c, p, w):
    m = np.zeros(NGn, np.int64)
    for ch in np.unique(CH): x = np.sort(p[c == ch]); g = np.flatnonzero(CH == ch); m[g] = np.searchsorted(x, TS[g] + w, "right") - np.searchsorted(x, TS[g] - w, "left")
    return m
def one(t):
    D = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); p = np.where(D.st.values == "+", D.s.values, D.e.values - 1); n = near(D.c.astype(str).values, p, 10000)
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; lk = np.zeros(NGn, bool)
    if os.path.exists(f) and os.path.getsize(f):
        P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(0.05)]
        if len(P): c5, p5 = P.c.values.astype(str), (P.s + P.off).values; lk = rule_abc(c5, p5)[0] | window(c5, p5, 10000)
    E, has = cicero(t); return n, len(D), lk, E, has
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool: r = pool.map(one, P79, chunksize=1)
    C = np.stack([x[0] for x in r]); N = np.array([x[1] for x in r]); L = np.stack([x[2] for x in r]); E = np.stack([x[3] for x in r]); own = np.array([P79.index(t) for t in TFS])
    B = np.load(f"{R}/m75_simple_binding_correlation/out/binding_counts.npz", allow_pickle=True); assert (B["X"][:, 1] == C[own]).all() and (B["reads"] == N[own]).all(), "10 kb counts differ from m75"; assert ((L[own] & OK) == LINK).all(), "links differ from Stage 1"
    print("checks passed; TFs without edge file:", [t for t, x in zip(P79, r) if not x[4]], "; linked genes per panel TF, median", np.median(L.sum(1)), "; panel TFs per gene, median", np.median(L.sum(0)))
    A = pd.read_csv(f"{XL}/data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz", sep="\t", header=None, usecols=[0, 1, 9], names=["c", "s", "o"]); napk = near(A.c.values.astype(str), (A.s + A.o).values, 10000)
    H = pd.read_csv(f"{XL}/data/HEK293T_chromHMM18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"]).sort_values(["c", "s"]); names = sorted(H.st.unique()); ST = np.zeros((NGn, len(names)), np.float32)
    for c, g in H.groupby("c"):
        j = np.flatnonzero(CH == c); k = np.searchsorted(g.s.values, TS[j], "right") - 1; ok = (k >= 0) & (TS[j] < g.e.values[np.maximum(k, 0)]); ST[j[ok], [names.index(v) for v in g.st.values[k[ok]]]] = 1
    print("genes without a ChromHMM state at the TSS", int((ST.sum(1) == 0).sum()))
    K = pd.read_csv(f"{XL}/complex_screen/candidates_frozen_v2/candidates_frozen_v2.tsv", sep="\t"); K = K[K.candidate.astype(str) == "True"]; assert len(K) == 1198, len(K); PT = np.zeros((79, 79), bool)
    for a, b in zip(K.tf_a, K.tf_b): i, j = P79.index(a), P79.index(b); PT[i, j] = PT[j, i] = True
    np.savez_compressed(f"{O}/panel_features.npz", panel=np.array(P79), own=own, C=C, reads=N, L=L, E=E, partner=PT, atac=np.log1p(B["ATAC"].T.astype(float)).astype(np.float32), atac_peaks=napk, chmm=ST, chmm_names=np.array(names)); print("partners per TF, median", np.median(PT.sum(1)), "done")
