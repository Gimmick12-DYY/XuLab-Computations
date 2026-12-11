# Benchmark alternatives inventory (metadata only): HEK293 / HEK293T single-TF perturbation expression data (A) and binding data (B) for the 79 panel TFs.
# Sources: ENCODE REST API, NCBI GEO (E-utilities), Schmitges 2016 (GSE76496) and Imbeault 2017 (GSE78099) sample lists, GEO search for Codebook. Read-only, no data files downloaded.
import json, re, sys, time, urllib.parse, urllib.request, datetime
import pandas as pd
OUT = sys.argv[1]; PTF = sys.argv[2].split(","); TODAY = datetime.date.today().isoformat()
PANEL = ["ADNP","AKAP8L","HP1","CHAMP1","CTCF","DDIT3","DNMT1","DR1","E2F3","E4F1","EPAS1","ETS2","EZH2","FLYWCH1","FOXC1","FOXJ3","FOXK1","GLYR1","HES1","HOXA10","HOXA5","HOXB6","HOXB8","HOXB9","HOXC4","HOXC9","HOXD10","MAZ","MBD3","MEF2A","MEF2D","MLX","MSX2","MTF2","NEUROD4","NFYA","NME2","NR1D2","NRF1","PA2G4","PCGF6","POGK","RBBP4","RBBP7","RBPJ","RELA","SAFB","SETDB1","SMARCA1","SOX12","SOX4","SRCAP","SREBF2","STAG2","TBX3","THAP6","TRAFD1","WIZ","XPA","ZBTB40","ZBTB43","ZBTB7A","ZIC2","ZNF143","ZNF282","ZNF367","ZNF503","ZNF507","ZNF512","ZNF512B","ZNF581","ZNF606","ZNF644","ZNF703","ZNF746","ZNF768","ZNF777","ZNF79","ZUFSP"]
assert len(PANEL) == 79
SYN = {t: [t] for t in PANEL}; SYN["HP1"] = ["CBX1", "CBX3", "CBX5"]; SYN["ZUFSP"] = ["ZUFSP", "ZUP1"]
HELD = {"CTCF": "data/CTCF_HEK293T_GSE103651_peaks.bed; data/CTCF_HEK293_peaks.bed (ENCODE)", "ZNF282": "data/ZNF282_HEK293_peaks.bed (GSM2466515)", "MAZ": "data/MAZ_HEK293_peaks.bed (ENCFF529XTF)", "ZIC2": "data/ZIC2_HEK293_peaks.bed (ENCFF359GIY)",
        "ZNF777": "data/ZNF777_HEK293_peaks.bed (ENCFF735CAY)", "ZBTB7A": "data/ZBTB7A_HEK293_peaks.bed (ENCFF114DGV)", "SETDB1": "data/SETDB1_HEK293_peaks.bed (ENCFF000ZTR reads)"}
NOPRED = set("CHAMP1,E2F3,E4F1,EPAS1,ETS2,HES1,HOXB6,HOXB8,HOXB9,HOXC4,HOXC9,HOXD10,HP1,MBD3,MSX2,NEUROD4,NME2,NR1D2,PA2G4,PCGF6,RBBP4,RBBP7,SMARCA1,SOX12,SOX4,SRCAP,STAG2,TBX3,THAP6,XPA,ZIC2,ZNF507,ZNF581,ZNF606,ZNF79,ZUFSP".split(","))
HEK = re.compile(r"HEK[\s-]?293T?|293T|293 cells|Flp-?In[\s-]?(T-REx[\s-]?)?293", re.I)
def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "inventory-script", "Accept": "application/json"}), timeout=120) as r: return r.read()
        except Exception as e:
            err = e; time.sleep(2 + 3 * k)
    raise err
def cell_of(text):
    t = text or ""; a = "HEK293T" if re.search(r"HEK[\s-]?293T|293T", t, re.I) else ""; b = "HEK293" if re.search(r"HEK[\s-]?293(?!T)|Flp-?In", t, re.I) else ""; return "+".join(x for x in (a, b) if x) or "not stated in summary"
# ---- ENCODE
def encode(params):
    q = "https://www.encodeproject.org/search/?" + urllib.parse.urlencode(params, doseq=True) + "&limit=all&format=json"
    return json.loads(get(q))["@graph"]
fields = ["accession", "target.label", "biosample_ontology.term_name", "assay_title", "replicates.biological_replicate_number", "files.output_type", "files.file_format", "files.file_size", "files.status"]
EC = encode({"type": "Experiment", "assay_title": "TF ChIP-seq", "replicates.library.biosample.donor.organism.scientific_name": "Homo sapiens", "status": "released", "field": fields}); print("ENCODE TF ChIP-seq experiments", len(EC), flush=True)
EP = encode({"type": "Experiment", "assay_title": ["shRNA RNA-seq", "CRISPRi RNA-seq", "CRISPR RNA-seq", "siRNA RNA-seq"], "status": "released", "field": fields}); print("ENCODE perturbation RNA-seq experiments", len(EP), flush=True)
def enc_rows(E, kind):
    rows = []
    for e in E:
        lab = (e.get("target") or {}).get("label", ""); base = re.sub(r"^(eGFP|HA|FLAG|3xFLAG|GFP)-", "", lab); tagged = base != lab
        for t in PANEL:
            if base in SYN[t]:
                bs = (e.get("biosample_ontology") or {}).get("term_name", ""); fl = [f for f in e.get("files", []) if f.get("status") in ("released", None)]
                pk = [f for f in fl if f.get("file_format") == "bed"]; reps = len({r.get("biological_replicate_number") for r in e.get("replicates", [])})
                rows.append({"TF": t, "source": "ENCODE", "accession": e["accession"], "kind": kind, "assay": e.get("assay_title"), "cell line as stated": bs, "HEK293 / HEK293T": bs in ("HEK293", "HEK293T"),
                             "tagged or endogenous": ("tagged (" + lab.split("-")[0] + ")") if tagged else "endogenous antibody", "biological replicates": reps,
                             "processed peaks / tables deposited": "yes, " + ", ".join(sorted({f.get("output_type") for f in pk})) if pk else ("yes (gene quantifications)" if kind == "A" and fl else "no peaks listed"),
                             "processed files size MB": round(sum(f.get("file_size", 0) for f in (pk if kind == "B" else [f for f in fl if f.get("file_format") == "tsv"])) / 1e6, 1),
                             "raw size MB (fastq)": round(sum(f.get("file_size", 0) for f in fl if f.get("file_format") == "fastq") / 1e6, 1)})
    return rows
B_enc = enc_rows(EC, "B"); A_enc = enc_rows(EP, "A")
# ---- GEO
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
def esearch(term, db="gds", n=500):
    j = json.loads(get(f"{EU}/esearch.fcgi?db={db}&retmode=json&retmax={n}&term=" + urllib.parse.quote(term))); time.sleep(0.4); return int(j["esearchresult"]["count"]), j["esearchresult"]["idlist"]
def esummary(ids, db="gds"):
    out = []
    for k in range(0, len(ids), 150):
        j = json.loads(get(f"{EU}/esummary.fcgi?db={db}&retmode=json&id=" + ",".join(ids[k:k + 150]))); time.sleep(0.4); out += [j["result"][i] for i in j["result"]["uids"]]
    return out
HEKQ = '(HEK293[All Fields] OR HEK293T[All Fields] OR "HEK 293"[All Fields] OR HEK-293[All Fields] OR 293T[All Fields])'
PERT = re.compile(r"knock[\s-]?down|knock[\s-]?out|\bKO\b|siRNA|shRNA|CRISPRi|dCas9|CRISPR|deplet|degron|dTAG|auxin|\bAID\b|overexpress|silenc", re.I)
def ptype(t):
    t = t or ""; out = []
    for k, p in (("degron", r"degron|dTAG|auxin|\bAID\b"), ("CRISPRi", r"CRISPRi|dCas9"), ("knockout", r"knock[\s-]?out|\bKO\b|CRISPR(?!i)|Cas9"), ("knockdown (si/shRNA)", r"siRNA|shRNA|knock[\s-]?down|silenc|deplet"), ("overexpression", r"overexpress")):
        if re.search(p, t, re.I): out.append(k)
    return ", ".join(out) or "unclear"
GA, GB, HITS = [], [], []
for t in PANEL:
    syms = SYN[t] + (["HP1"] if t == "HP1" else []); sq = "(" + " OR ".join(f'"{s}"[All Fields]' for s in syms) + ")"
    for kind, extra in (("A", '(knockdown OR knockout OR siRNA OR shRNA OR CRISPR OR CRISPRi OR depletion OR degron OR dTAG OR overexpression) AND ("expression profiling by high throughput sequencing"[DataSet Type] OR "expression profiling by array"[DataSet Type])'),
                        ("B", '("genome binding/occupancy profiling by high throughput sequencing"[DataSet Type])')):
        n, ids = esearch(f'{sq} AND {HEKQ} AND {extra} AND "Homo sapiens"[Organism] AND gse[Entry Type]')
        S = esummary(ids) if ids else []; HITS.append({"TF": t, "data": kind, "GEO series matching the search": n})
        for s in S:
            txt = (s.get("title", "") + " " + s.get("summary", "")); rx = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, syms)) + r")(?![A-Za-z0-9])")
            in_title = bool(rx.search(s.get("title", ""))); in_sum = bool(rx.search(txt))
            if not in_sum: continue
            row = {"TF": t, "source": "GEO", "accession": s.get("accession"), "title": s.get("title"), "data type": s.get("gdstype"), "samples": s.get("n_samples"), "cell line as stated": cell_of(txt),
                   "TF named in title": in_title, "supplementary files": s.get("suppfile") or "none listed", "processed table / peaks deposited": "yes" if re.search(r"TXT|TSV|XLSX?|CSV|BED|NARROWPEAK|BW|BIGWIG|WIG", (s.get("suppfile") or ""), re.I) else "check", "date": s.get("pdat")}
            if kind == "A": row["perturbation (from summary)"] = ptype(txt); row["assay"] = "nascent RNA" if re.search(r"PRO-seq|TT-seq|SLAM|4sU|GRO-seq|nascent", txt, re.I) else s.get("gdstype"); GA.append(row)
            else: row["assay"] = "ChIP-exo" if re.search(r"ChIP-exo", txt, re.I) else ("CUT&RUN" if re.search(r"CUT&RUN|CUT and RUN|CUT&Tag", txt, re.I) else "ChIP-seq (or other occupancy)"); GB.append(row)
    print(t, flush=True)
GA = pd.DataFrame(GA); GB = pd.DataFrame(GB)
# raw size for A candidates named in the title (SRA)
def sra_mb(acc):
    n, ids = esearch(f"{acc}[All Fields]", db="sra", n=500)
    if not ids: return None
    tot = 0
    for s in esummary(ids, db="sra"):
        for m in re.finditer(r'total_bases="(\d+)"', s.get("runs", "")): tot += int(m.group(1))
    return round(tot / 1e6, 0)  # megabases
if len(GA):
    GA["raw size (SRA megabases)"] = [sra_mb(a) if f else None for a, f in zip(GA.accession, GA["TF named in title"])]
# ---- published HEK293 collections
def gse_titles(acc):
    txt = get(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=gsm&form=text&view=brief").decode(errors="ignore"); time.sleep(0.5)
    return re.findall(r"!Sample_title = (.*)", txt)
PUB = []
for acc, ref in (("GSE76496", "Schmitges et al. 2016, GFP-tagged ChIP-seq, HEK293"), ("GSE78099", "Imbeault et al. 2017, HA-tagged ChIP-exo, HEK293T")):
    try: tl = gse_titles(acc)
    except Exception as e: PUB.append({"collection": ref, "accession": acc, "status": f"not reachable: {e}"}); continue
    for t in PANEL:
        hit = [x for x in tl if re.search(r"(?<![A-Za-z0-9])(" + "|".join(SYN[t]) + r")(?![A-Za-z0-9])", x)]
        if hit: PUB.append({"collection": ref, "accession": acc, "TF": t, "samples": len(hit), "sample titles": "; ".join(hit[:6]), "status": "in collection (series supplementary files hold peaks)"})
    PUB.append({"collection": ref, "accession": acc, "TF": "(all samples)", "samples": len(tl), "status": "sample list read"})
n, ids = esearch('Codebook[All Fields] AND "Homo sapiens"[Organism] AND gse[Entry Type]')
for s in (esummary(ids) if ids else []):
    acc = s.get("accession")
    try: tl = gse_titles(acc)
    except Exception: tl = []
    for t in PANEL:
        hit = [x for x in tl if re.search(r"(?<![A-Za-z0-9])(" + "|".join(SYN[t]) + r")(?![A-Za-z0-9])", x)]
        if hit: PUB.append({"collection": "Codebook (GEO search 'Codebook')", "accession": acc, "TF": t, "samples": len(hit), "sample titles": "; ".join(hit[:6]), "status": f"{s.get('title')} | {s.get('gdstype')} | cell line {cell_of(s.get('summary', '') + s.get('title', ''))}"})
PUB = pd.DataFrame(PUB)
# ---- assemble
A = pd.concat([pd.DataFrame(A_enc), GA], ignore_index=True); B = pd.concat([pd.DataFrame(B_enc), GB], ignore_index=True)
def usableA(r): return (r.get("source") == "ENCODE" and r.get("HEK293 / HEK293T") is True) or (r.get("source") == "GEO" and bool(r.get("TF named in title")) and r.get("cell line as stated") != "not stated in summary" and r.get("perturbation (from summary)") not in ("unclear", "overexpression"))
def usableB(r): return (r.get("source") == "ENCODE" and r.get("HEK293 / HEK293T") is True) or (r.get("source") == "GEO" and bool(r.get("TF named in title")) and r.get("cell line as stated") != "not stated in summary")
A["usable candidate (HEK293/T, TF perturbed per title)"] = [usableA(r) for r in A.to_dict("records")] if len(A) else []
B["usable candidate (HEK293/T, TF named in title)"] = [usableB(r) for r in B.to_dict("records")] if len(B) else []
pubTF = set(PUB.TF.dropna()) - {"(all samples)"} if len(PUB) and "TF" in PUB else set()
SA = set(A.loc[A.iloc[:, -1] == True, "TF"]) if len(A) else set(); SB = set(B.loc[B.iloc[:, -1] == True, "TF"]) | pubTF | set(HELD)
other_chip = {t: sorted({r["cell line as stated"] for r in B_enc if r["TF"] == t and not r["HEK293 / HEK293T"]}) for t in PANEL}
other_kd = {t: sorted({r["cell line as stated"] for r in A_enc if r["TF"] == t and not r["HEK293 / HEK293T"]}) for t in PANEL}
C = pd.DataFrame([{"TF": t, "in Perturb-seq 63": t in PTF, "A: HEK293/T perturbation expression (candidate)": t in SA, "B: HEK293/T binding": t in SB, "B: already held in data/": HELD.get(t, ""), "Chromnitron prediction track (not binding data)": t not in NOPRED,
                   "B via Schmitges / Imbeault / Codebook": t in pubTF, "ENCODE ChIP in other cell lines (not counted)": ", ".join(other_chip[t]), "ENCODE knockdown RNA-seq in other cell lines (not counted)": ", ".join(other_kd[t])} for t in PANEL])
def lst(m): return ", ".join(C.TF[m])
SUM = pd.DataFrame([{"set": s, "TFs": int(m0.sum()), "with A": int((m0 & C.iloc[:, 2]).sum()), "with B": int((m0 & C.iloc[:, 3]).sum()), "with both": int((m0 & C.iloc[:, 2] & C.iloc[:, 3]).sum()), "with neither": int((m0 & ~C.iloc[:, 2] & ~C.iloc[:, 3]).sum()),
                     "TFs with both": lst(m0 & C.iloc[:, 2] & C.iloc[:, 3]), "TFs with A only": lst(m0 & C.iloc[:, 2] & ~C.iloc[:, 3]), "TFs with B only": lst(m0 & ~C.iloc[:, 2] & C.iloc[:, 3]), "TFs with neither": lst(m0 & ~C.iloc[:, 2] & ~C.iloc[:, 3])}
                    for s, m0 in (("79 panel TFs", pd.Series(True, index=C.index)), ("63 Perturb-seq TFs", C.iloc[:, 1]))])
NOTES = [f"Search date {TODAY}. Metadata only; no data files downloaded.",
         "ENCODE: REST search, assay 'TF ChIP-seq' (human, released) and 'shRNA / CRISPRi / CRISPR / siRNA RNA-seq'; target label matched with tag prefixes (eGFP-, HA-, FLAG-) removed. Peak size = released bed files; raw = fastq.",
         f"GEO (E-utilities, db gds, GSE only): (symbol[All Fields]) AND {HEKQ} AND perturbation words AND expression data types (A) / 'genome binding/occupancy profiling by high throughput sequencing' (B), Homo sapiens. Rows kept only if the symbol appears as a whole word in title or summary. 'Usable candidate' = TF named in the series title and HEK293/T stated (and, for A, a knockdown / knockout / CRISPRi / degron word) -- automatic screen, needs a manual read before use.",
         "HP1 searched as CBX1, CBX3, CBX5 and 'HP1'; ZUFSP as ZUFSP and ZUP1. Short symbols (e.g. DR1, MAZ, XPA, MLX) can match unrelated text; the title rule limits this.",
         "Schmitges 2016 (GSE76496) and Imbeault 2017 (GSE78099): sample titles read from GEO and matched to the panel. Codebook: GEO series found by the word 'Codebook'; sample titles matched.",
         "KnockTF 2.0 (licpathway.net/KnockTF and bio.liclab.net/KnockTFv2): HTTP 502 from the Mac and Longleaf on the search date -- not queried, coverage not guessed.",
         "ChIP-Atlas: reachable, but its experiment table is a multi-hundred-MB file (over the few-MB limit for this inventory); not queried. Its sources are GEO / SRA, which the GEO search covers in part.",
         "Raw size for GEO A candidates named in the title: SRA total bases (megabases), not bytes. Sizes for other GEO rows not retrieved.",
         "Other cell lines (K562, HepG2, ...) are listed in sheet C columns only and not counted as coverage."]
with pd.ExcelWriter(OUT) as w:
    SUM.to_excel(w, sheet_name="C_summary", index=False); C.to_excel(w, sheet_name="C_per_TF", index=False); A.to_excel(w, sheet_name="A_perturbation_expression", index=False); B.to_excel(w, sheet_name="B_binding", index=False)
    PUB.to_excel(w, sheet_name="B_collections", index=False); pd.DataFrame(HITS).to_excel(w, sheet_name="GEO_search_counts", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 400); print(SUM.T.to_string()); print("A rows", len(A), "B rows", len(B), "collections", len(PUB)); print("done")
