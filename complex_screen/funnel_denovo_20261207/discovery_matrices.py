"""PWMs of the discovery-only de novo words per passing pair (companion to denovo_funnel.py, which writes the held-out ones).

Reads pair_denovo_motif_1198.tsv (discovery_id_A / discovery_id_B) and the per-TF de novo words (prepare_denovo_words.denovo);
writes motif_matrices_denovo_discovery.tsv in the motif_matrices_denovo.tsv layout.
Run on Longleaf:  python discovery_matrices.py
"""
import sys
from pathlib import Path

import pandas as pd

X = Path("/work/users/d/y/dyy12/XuLab")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(X / "paper_figures/figure4"))
from prepare_denovo_words import denovo  # noqa: E402

P = pd.read_csv(HERE / "pair_denovo_motif_1198.tsv", sep="\t")
P = P[P.motif_discovery == "pass"]
W = {}
mats = []
for r in P.itertuples():
    for who, i in (("A", r.discovery_id_A), ("B", r.discovery_id_B)):
        tf = i.rsplit("_", 1)[0]
        if tf not in W:
            W[tf] = {m["id"]: m for m in denovo(tf)}
        m = W[tf][i]
        M = m["M"] / m["M"].sum(1, keepdims=True)
        for j, v in enumerate(M):
            mats.append(dict(pair=r.pair, tf=who, word=m["cons"], position=j + 1, A=v[0], C=v[1], G=v[2], T=v[3]))
pd.DataFrame(mats).to_csv(HERE / "motif_matrices_denovo_discovery.tsv", sep="\t", index=False)
print(len(P), "pairs")
