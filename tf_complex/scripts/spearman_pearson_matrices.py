# Spearman (primary) and Pearson TF x TF correlations for the five ChromHMM matrices.
# Read-only on Longleaf; prints one JSON object to stdout. Run from tf_complex/ in the tf_complex env:
#   python - < spearman_pearson_matrices.py > sp_mats.json
# Elements: work/chromhmm_elements_counts (reads/cell per ChromHMM element, 79 TFs).
#   all / noquies / tss / enhancer = element subsets; correlations over elements with any read.
# Wang 18-state: Dr. Wang's TF1000cells_bin1000_chromHMM18.pmat.h5ad (cells x 398,576 elements),
#   reads summed per TF and per state, RPKM, then correlated across the 18 states.
# Each matrix is reported raw and after SpQN (cell-count covariate), both for Pearson and Spearman.
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

TFC = Path.cwd()
sys.path.insert(0, str(TFC / "scripts"))
from compartment_rpkm_correlation import load_cells, spqn, _confound  # noqa: E402

ROOT = TFC.parent
W = TFC / "work" / "chromhmm_elements_counts"
H5 = "/vast/som/xujie_lab/TAGATG-293T/combined/Cell1000/TF1000cells_bin1000_chromHMM18.pmat.h5ad"
META = ROOT / "data" / "TF1000cells.meta.csv"

tfs = W.joinpath("tfs.txt").read_text().split()
cells = load_cells(META)
depth = np.array([cells[t.lower()] for t in tfs], float)
M = np.asarray(sp.load_npz(W / "element_matrix.npz").todense(), dtype=np.float64)
el = np.genfromtxt(W / "elements.tsv", dtype=str, skip_header=1, delimiter="\t")
state = el[:, 3]
log = lambda *a: print(*a, file=sys.stderr, flush=True)
log("[matrix]", M.shape, len(tfs))


def spear(X):
    return np.corrcoef(np.apply_along_axis(rankdata, 0, X), rowvar=False)


def pack(X, label):
    P = np.nan_to_num(np.corrcoef(X, rowvar=False))
    S = np.nan_to_num(spear(X))
    out = {"n_units": int(X.shape[0])}
    for k, R in (("pearson", P), ("spearman", S)):
        Rn = spqn(R, depth)
        out[k] = np.round(R, 5).tolist()
        out[k + "_spqn"] = np.round(Rn, 5).tolist()
        out[k + "_confound"] = [round(_confound(R, depth), 3), round(_confound(Rn, depth), 3)]
    log(f"[{label}] units={X.shape[0]:,} confound P={out['pearson_confound']} S={out['spearman_confound']}")
    return out, P


TSS = ["TssA", "TssFlnk", "TssFlnkU", "TssFlnkD"]
ENH = ["EnhA1", "EnhA2", "EnhG1", "EnhG2", "EnhWk"]
subsets = {
    "all": np.ones(len(state), bool),
    "noquies": state != "Quies",
    "tss": np.isin(state, TSS),
    "tss_biv": np.isin(state, TSS + ["TssBiv"]),
    "enhancer": np.isin(state, ENH),
    "enhancer_biv": np.isin(state, ENH + ["EnhBiv"]),
}
stored = {"all": "results_chromhmm_elements_counts_spqn/spqn_similarity_genome.tsv",
          "noquies": "results_chromhmm_elements_counts_spqn_noquies/spqn_similarity_noquies.tsv",
          "tss": "results_chromhmm_elements_counts_spqn_tss/spqn_similarity_tss.tsv",
          "tss_biv": "results_chromhmm_elements_counts_spqn_tss/spqn_similarity_tss.tsv",
          "enhancer": "results_chromhmm_elements_counts_spqn_enhancer/spqn_similarity_enhancer.tsv",
          "enhancer_biv": "results_chromhmm_elements_counts_spqn_enhancer/spqn_similarity_enhancer.tsv"}


def read_stored(path):
    lines = (TFC / path).read_text().splitlines()
    lab = lines[0].split("\t")[1:]
    A = np.array([[float(v) for v in l.split("\t")[1:]] for l in lines[1:]])
    o = [lab.index(t) for t in tfs]
    return A[np.ix_(o, o)]


res = {"tfs": tfs, "cells": depth.astype(int).tolist(), "mats": {}, "check": {}}
for name, m in subsets.items():
    X = M[m]
    X = X[X.sum(1) > 0]
    out, P = pack(X, name)
    res["mats"][name] = out
    # does our Pearson+SpQN reproduce the deck's stored matrix? (identifies the subset definition)
    res["check"][name] = float(np.abs(spqn(P, depth) - read_stored(stored[name])).max())
    log(f"[{name}] max |SpQN Pearson - stored| = {res['check'][name]:.2e}")

# Dr. Wang's 18-state analysis from the lab h5ad
import h5py  # noqa: E402
with h5py.File(H5, "r") as f:
    X = sp.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]))
    bc = f["obs/_index"][:].astype(str)
    var = f["var/_index"][:].astype(str)
cell_tf = {}
with open(META) as fh:
    next(fh)
    for ln in fh:
        p = ln.rstrip("\n").split(",")
        cell_tf[p[3]] = p[2].lower()
ti = {t: i for i, t in enumerate(tfs)}
rows = [ti.get(cell_tf.get(b, ""), -1) for b in bc]
keep = np.array([r >= 0 for r in rows])
A = sp.csr_matrix((np.ones(keep.sum()), (np.array(rows)[keep], np.where(keep)[0])), shape=(len(tfs), len(bc)))
TE = np.asarray((A @ X).todense())                       # TF x element reads
log("[wang] cells matched", int(keep.sum()), "of", len(bc), "reads", TE.sum())
key = {f"{c}:{s}-{e}": st for c, s, e, st in el[:, :4]}
vstate = np.array([key.get(v, "NA") for v in var])
bp = np.array([int(v.split(":")[1].split("-")[1]) - int(v.split(":")[1].split("-")[0]) for v in var])
states = sorted(set(vstate) - {"NA"})
log("[wang] unmatched elements", int((vstate == "NA").sum()))
S18 = np.column_stack([TE[:, vstate == s].sum(1) for s in states])     # TF x state reads
L18 = np.array([bp[vstate == s].sum() for s in states], float)
rpkm = S18 / (L18[None, :] / 1e3) / (TE.sum(1, keepdims=True) / 1e6)
out, _ = pack(rpkm.T, "wang18")
out["states"] = states
out["rpkm"] = np.round(rpkm, 4).tolist()
res["mats"]["wang18"] = out
print(json.dumps(res))
