# Per-TF summary of what was gathered into data/benchmark_alternatives (from manifest.tsv). Writes what_we_gathered.tsv next to the manifest.
import pandas as pd, re
B = "/work/users/d/y/dyy12/XuLab/data/benchmark_alternatives"
PANEL = ["ADNP","AKAP8L","HP1","CHAMP1","CTCF","DDIT3","DNMT1","DR1","E2F3","E4F1","EPAS1","ETS2","EZH2","FLYWCH1","FOXC1","FOXJ3","FOXK1","GLYR1","HES1","HOXA10","HOXA5","HOXB6","HOXB8","HOXB9","HOXC4","HOXC9","HOXD10","MAZ","MBD3","MEF2A","MEF2D","MLX","MSX2","MTF2","NEUROD4","NFYA","NME2","NR1D2","NRF1","PA2G4","PCGF6","POGK","RBBP4","RBBP7","RBPJ","RELA","SAFB","SETDB1","SMARCA1","SOX12","SOX4","SRCAP","SREBF2","STAG2","TBX3","THAP6","TRAFD1","WIZ","XPA","ZBTB40","ZBTB43","ZBTB7A","ZIC2","ZNF143","ZNF282","ZNF367","ZNF503","ZNF507","ZNF512","ZNF512B","ZNF581","ZNF606","ZNF644","ZNF703","ZNF746","ZNF768","ZNF777","ZNF79","ZUFSP"]
m = pd.read_csv(f"{B}/manifest.tsv", sep="\t"); m["st"] = m.status.fillna("").str.replace(r" \(.*", "", regex=True)
expr = m["assay or perturbation"].fillna("").str.startswith("A ")
cur = pd.read_csv(f"{B}/curated/curated_counts_per_TF.tsv", sep="\t")
kt = pd.read_csv(f"{B}/knocktf/knocktf_v2_panel_TFs.tsv", sep="\t", usecols=["Sample_ID", "TF"]).drop_duplicates()
S2T = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; kt["TF"] = kt.TF.map(lambda x: S2T.get(x, x))
HELD = {"CTCF": "CTCF_HEK293_peaks (ENCFF314ZAL), GSE103651 ChIP-nexus, majority set", "ZNF282": "GSM2466515 ChIP-exo", "MAZ": "ENCFF529XTF", "ZIC2": "ENCFF359GIY", "ZNF777": "ENCFF735CAY", "ZBTB7A": "ENCFF114DGV", "SETDB1": "ENCFF000ZTR (reads-based peaks)"}
rows = []
for t in PANEL:
    d = m[(m.TF == t) & (m.st == "downloaded")]; big = m[(m.TF == t) & m.st.str.startswith("large")]
    de, db = d[expr.loc[d.index]], d[~expr.loc[d.index]]
    def desc(x): return "; ".join(f"{s} {', '.join(sorted(set(x[x.source == s].accession.astype(str))))} ({len(x[x.source == s])} files)" for s in sorted(set(x.source))) if len(x) else ""
    c = cur[cur.TF == t]
    rows.append({"TF": t, "expression after perturbation, HEK293/T, downloaded": desc(de), "KnockTF datasets (cell line not given)": ", ".join(kt[kt.TF == t].Sample_ID),
                 "binding, HEK293/T, downloaded": desc(db), "binding already held": HELD.get(t, ""),
                 "curated targets": "; ".join(f"{r.list} {r.targets}" for r in c.itertuples()),
                 "large items available (not downloaded)": "; ".join(f"{a} {k}: {mb/1e3:.1f} GB" for (a, k), mb in big.assign(k=big.status.str.extract(r"\((.*)\)")[0]).groupby(["accession", "k"])["size MB"].sum().items()),
                 "large total GB": round(big["size MB"].fillna(0).sum() / 1e3, 1)})
W = pd.DataFrame(rows); W.to_csv(f"{B}/what_we_gathered.tsv", sep="\t", index=False)
hb = W["binding, HEK293/T, downloaded"].ne("") | W["binding already held"].ne(""); he = W["expression after perturbation, HEK293/T, downloaded"].ne(""); hc = W["curated targets"].ne("")
print("binding", hb.sum(), ", ".join(W.TF[hb])); print("expression", he.sum(), ", ".join(W.TF[he])); print("both", (hb & he).sum(), ", ".join(W.TF[hb & he])); print("curated", hc.sum())
print("downloaded MB", round(m[m.st == "downloaded"]["size MB"].sum(), 1), "files", (m.st == "downloaded").sum()); print("large GB", round(m[m.st.str.startswith("large")]["size MB"].sum() / 1e3, 1))
print(m[m.st.str.startswith("large")].assign(k=lambda x: x.status.str.extract(r"\((.*)\)")[0]).groupby("k")["size MB"].sum().div(1e3).round(1).to_string())
print(m[m.st == "not downloaded"][["TF", "accession", "file", "status"]].to_string())
