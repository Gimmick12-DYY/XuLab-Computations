#!/usr/bin/env python
"""Inventory of HEK293 / HEK293T bulk TF ChIP for the 79 panel TFs (ENCODE API + ChIP-Atlas list); no data downloads.
Writes results_293T_analysis/fig2_qc/round13/chip_inventory_293.tsv."""
import json
import urllib.request
from pathlib import Path

import pandas as pd

X = Path("/work/users/d/y/dyy12/XuLab")
import sys
sys.path.insert(0, str(X / "downstream/fig2_qc"))
from fig2_common import INP  # noqa: E402
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
assert len(TF79) == 79, len(TF79)
ALIAS = {"HP1": ["CBX5", "CBX3", "CBX1"]}
LOCAL = {"CTCF": "ENCFF314ZAL", "MAZ": "MAZ_HEK293_peaks.bed", "ZBTB7A": "", "ZIC2": "", "ZNF777": "", "ZNF282": "GSM2466515 (own MACS2)"}
BROAD = {"EZH2", "SETDB1", "HP1", "CBX5", "CBX3", "CBX1", "MTF2", "PCGF6", "RBBP4", "RBBP7", "GLYR1", "MBD3", "DNMT1", "SMARCA1", "SRCAP", "STAG2", "SAFB"}


def get(url):
    r = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "inventory-script"})
    return json.load(urllib.request.urlopen(r, timeout=60))


def head_size(url):
    try:
        r = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "inventory-script"})
        return int(urllib.request.urlopen(r, timeout=60).headers.get("Content-Length") or 0)
    except Exception:
        return 0


rows = []
for tf in TF79:
    for tgt in ALIAS.get(tf, [tf]):
        q = ("https://www.encodeproject.org/search/?type=Experiment&assay_title=TF+ChIP-seq&status=released&target.label=" + tgt
             + "&biosample_ontology.term_name=HEK293&biosample_ontology.term_name=HEK293T&format=json&limit=all&frame=embedded")
        try:
            G = get(q)["@graph"]
        except Exception:
            G = []
        for e in G:
            fs = [f for f in e.get("files", []) if f.get("assembly") == "GRCh38" and f.get("status") == "released"]
            pk = [f for f in fs if f.get("file_format") == "bed" and f.get("output_type") in ("conservative IDR thresholded peaks", "IDR thresholded peaks", "optimal IDR thresholded peaks")]
            pk = sorted(pk, key=lambda f: ({"conservative IDR thresholded peaks": 0, "optimal IDR thresholded peaks": 1}.get(f["output_type"], 2), -len(f.get("biological_replicates", []))))
            bw = [f for f in fs if f.get("file_format") == "bigWig" and f.get("output_type") == "fold change over control"]
            bw = sorted(bw, key=lambda f: -len(f.get("biological_replicates", [])))
            rows.append(dict(TF=tf, target=tgt, source="ENCODE", accession=e["accession"], cell=e["biosample_ontology"]["term_name"],
                             summary=e.get("biosample_summary", "")[:80], peak_file=pk[0]["accession"] if pk else "", peak_type=pk[0]["output_type"] if pk else "none",
                             peak_MB=round(pk[0].get("file_size", 0) / 1e6, 2) if pk else 0, bigwig=bw[0]["accession"] if bw else "",
                             bigwig_MB=round(bw[0].get("file_size", 0) / 1e6, 1) if bw else 0, audit=",".join(sorted(e.get("audit", {}).keys()))))
        print(tf, tgt, "ENCODE", len(G), flush=True)

E = pd.read_csv(X / "data/external/chipatlas/experimentList.tab", sep="\t", header=None, usecols=range(9), on_bad_lines="skip", dtype=str)
E = E[(E[1] == "hg38") & E[5].isin(["HEK293", "HEK293T", "293", "293T", "HEK 293", "HEK-293", "HEK293FT", "Flp-In T-REx 293", "HEK293 T-REx", "T-REx-293"])]
names = {a: tf for tf in TF79 for a in ALIAS.get(tf, [tf])}
E = E[E[3].isin(names)]
for r in E.itertuples():
    srx = r._1; tf = names[r._4]
    pkurl = f"https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{srx}.05.bed"; bwurl = f"https://chip-atlas.dbcls.jp/data/hg38/eachData/bw/{srx}.bw"
    rows.append(dict(TF=tf, target=r._4, source="ChIP-Atlas", accession=srx, cell=r._6, summary=str(r._9)[:80], peak_file=f"{srx}.05.bed", peak_type="MACS2 q<1e-5 (ChIP-Atlas)",
                     peak_MB=round(head_size(pkurl) / 1e6, 2), bigwig=f"{srx}.bw", bigwig_MB=round(head_size(bwurl) / 1e6, 1), audit=r._3))
    print(tf, srx, r._6, flush=True)
R = pd.DataFrame(rows)
R["broad_or_repressive"] = R.TF.isin(BROAD) | R.target.isin(BROAD)
R.to_csv(X / "results_293T_analysis/fig2_qc/round13/chip_inventory_293.tsv", sep="\t", index=False)
print(R.groupby(["TF", "source"]).size().unstack(fill_value=0).to_string())
