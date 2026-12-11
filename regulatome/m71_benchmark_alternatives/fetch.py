# Gather processed public data for the 79 panel TFs (HEK293 / HEK293T) into data/benchmark_alternatives/, with a manifest.
# Processed files only (peaks, DE / count tables, supplementary tables) up to 200 MB a file and 5 GB in total.
# FASTQ, BAM, bigWig and other signal tracks, and archives, are listed with sizes but not downloaded.
# Files already held in XuLab/data are marked "have" and not downloaded again. No analysis.
import csv, glob, hashlib, json, os, re, sys, time, datetime, urllib.parse, urllib.request
import pandas as pd
D = "/work/users/d/y/dyy12/XuLab/data"; OUT = f"{D}/benchmark_alternatives"; TODAY = datetime.date.today().isoformat()
MAXF, MAXT = 200e6, 5e9
PANEL = ["ADNP","AKAP8L","HP1","CHAMP1","CTCF","DDIT3","DNMT1","DR1","E2F3","E4F1","EPAS1","ETS2","EZH2","FLYWCH1","FOXC1","FOXJ3","FOXK1","GLYR1","HES1","HOXA10","HOXA5","HOXB6","HOXB8","HOXB9","HOXC4","HOXC9","HOXD10","MAZ","MBD3","MEF2A","MEF2D","MLX","MSX2","MTF2","NEUROD4","NFYA","NME2","NR1D2","NRF1","PA2G4","PCGF6","POGK","RBBP4","RBBP7","RBPJ","RELA","SAFB","SETDB1","SMARCA1","SOX12","SOX4","SRCAP","SREBF2","STAG2","TBX3","THAP6","TRAFD1","WIZ","XPA","ZBTB40","ZBTB43","ZBTB7A","ZIC2","ZNF143","ZNF282","ZNF367","ZNF503","ZNF507","ZNF512","ZNF512B","ZNF581","ZNF606","ZNF644","ZNF703","ZNF746","ZNF768","ZNF777","ZNF79","ZUFSP"]
SYN = {t: [t] for t in PANEL}; SYN["HP1"] = ["CBX1", "CBX3", "CBX5"]; SYN["ZUFSP"] = ["ZUFSP", "ZUP1"]
S2T = {s: t for t, ss in SYN.items() for s in ss}
HAVE_ENCFF = {"ENCFF314ZAL", "ENCFF529XTF", "ENCFF359GIY", "ENCFF735CAY", "ENCFF114DGV", "ENCFF000ZTR"}
HAVE_GSM = {"GSM2466515", "GSM2777335", "GSM2777336"}
def get(url, tries=4, head=False):
    for k in range(tries):
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "xulab-fetch", "Accept": "*/*"}, method="HEAD" if head else "GET")
            with urllib.request.urlopen(rq, timeout=300) as r: return r if head else r.read()
        except Exception as e:
            err = e; time.sleep(3 + 5 * k)
    raise err
def size_of(url):
    try: return int(get(url, head=True).headers.get("Content-Length") or -1)
    except Exception: return -1
RAW = re.compile(r"\.(fastq|fq|bam|cram|sra)(\.gz)?$|_RAW\.tar$|\.tar(\.gz)?$", re.I)
TRACK = re.compile(r"\.(bw|bigwig|tdf|wig|bedgraph|bdg|bg)(\.gz)?$", re.I)
PROC = re.compile(r"\.(bed|narrowpeak|broadpeak|txt|tsv|csv|xlsx?|peaks|gtf|counts?|rpkm|fpkm|tpm|mtx|h5|rds)(\.gz)?$", re.I)
ROWS = []; used = [0]
def record(tf, src, acc, sample, fname, url, cell, assay, reps, build, kind_hint=None, md5=None, size=None, extra=""):
    size = size if size is not None else size_of(url)
    cls = "raw" if RAW.search(fname) else "track" if TRACK.search(fname) else "processed" if (PROC.search(fname) or kind_hint == "processed") else "other"
    sub = f"{OUT}/{src}/{tf}"; lp = f"{sub}/{fname}"; status = ""
    if cls in ("raw", "track"): status = f"large/raw, not downloaded ({cls})"
    elif cls == "other": status = "not downloaded (unrecognised file type)"
    elif size > MAXF: status = "processed but over 200 MB, not downloaded"
    elif used[0] + max(size, 0) > MAXT: status = "not downloaded (5 GB total cap reached)"
    else:
        os.makedirs(sub, exist_ok=True)
        try:
            if not os.path.exists(lp):
                b = get(url); open(lp, "wb").write(b)
            b = open(lp, "rb").read(); size = len(b); used[0] += size; md5c = hashlib.md5(b).hexdigest()
            status = "downloaded" + ("" if md5 is None or md5 == md5c else " (md5 differs from source)"); md5 = md5c
        except Exception as e: status = f"failed: {e}"; lp = ""
    if not status.startswith("downloaded"): lp = ""
    ROWS.append({"TF": tf, "source": src, "accession": acc, "sample": sample, "file": fname, "source URL": url, "local path": lp, "size MB": round(size / 1e6, 2) if size and size > 0 else "", "md5": md5 or "",
                 "date": TODAY, "cell line as stated": cell, "assay or perturbation": assay, "replicates": reps, "genome build": build, "status": status, "note": extra})
def have(tf, src, acc, sample, fname, path, cell, assay, reps, build, note=""):
    ROWS.append({"TF": tf, "source": src, "accession": acc, "sample": sample, "file": fname, "source URL": "", "local path": path, "size MB": round(os.path.getsize(path) / 1e6, 2) if os.path.exists(path) else "", "md5": "",
                 "date": TODAY, "cell line as stated": cell, "assay or perturbation": assay, "replicates": reps, "genome build": build, "status": "have", "note": note})
# ---------------- ENCODE (HEK293 / HEK293T, panel TFs)
q = ("https://www.encodeproject.org/search/?type=Experiment&status=released&limit=all&format=json&biosample_ontology.term_name=HEK293&biosample_ontology.term_name=HEK293T"
     "&assay_title=TF+ChIP-seq&assay_title=shRNA+RNA-seq&assay_title=CRISPRi+RNA-seq&assay_title=CRISPR+RNA-seq&assay_title=siRNA+RNA-seq&field=accession&field=target.label&field=assay_title&field=biosample_ontology.term_name")
EX = json.loads(get(q))["@graph"]
for e in EX:
    lab = (e.get("target") or {}).get("label", ""); base = re.sub(r"^(eGFP|HA|FLAG|3xFLAG|GFP)-", "", lab)
    if base not in S2T: continue
    tf = S2T[base]; acc = e["accession"]; ej = json.loads(get(f"https://www.encodeproject.org/experiments/{acc}/?format=json&frame=embedded"))
    cell = ej["biosample_ontology"]["term_name"]; assay = ej["assay_title"] + (f" ({lab.split('-')[0]}-tagged)" if base != lab else " (endogenous antibody)")
    reps = len({r["biological_replicate_number"] for r in ej.get("replicates", [])})
    for f in ej.get("files", []):
        if f.get("status") != "released": continue
        ff, ot, asm = f.get("file_format"), f.get("output_type", ""), f.get("assembly", "")
        url = "https://www.encodeproject.org" + f["href"]; fname = url.rsplit("/", 1)[1]
        if f["accession"] in HAVE_ENCFF:
            have(tf, "encode", acc, f["accession"], fname, "", cell, assay, reps, asm, f"held in XuLab/data ({ot})"); continue
        if ff == "bed" and asm == "GRCh38" and re.search(r"IDR thresholded peaks|pseudoreplicated peaks|replicated peaks", ot):
            record(tf, "encode", acc, f["accession"] + " " + ot, fname, url, cell, assay, reps, asm, md5=f.get("md5sum"), size=f.get("file_size"))
        elif ff == "tsv" and re.search(r"gene quantifications", ot) and asm == "GRCh38":
            record(tf, "encode", acc, f["accession"] + " " + ot, fname, url, cell, assay, reps, asm, kind_hint="processed", md5=f.get("md5sum"), size=f.get("file_size"))
        elif ff in ("fastq", "bam", "bigWig"):
            ROWS.append({"TF": tf, "source": "encode", "accession": acc, "sample": f["accession"] + " " + ot, "file": fname, "source URL": url, "local path": "", "size MB": round(f.get("file_size", 0) / 1e6, 2), "md5": f.get("md5sum", ""),
                         "date": TODAY, "cell line as stated": cell, "assay or perturbation": assay, "replicates": reps, "genome build": asm, "status": f"large/raw, not downloaded ({ff})", "note": ""})
print("ENCODE done", len(ROWS), flush=True)
# ---------------- ChIP-Atlas (cell type 293 / HEK293-T-REx, hg38): MACS2 peaks q < 1e-05 (bed05)
CA = pd.read_csv(f"{D}/external/chipatlas/experimentList.tab", sep="\t", header=None, usecols=range(9), names=["srx", "genome", "aclass", "antigen", "cclass", "cell", "cdesc", "log", "title"], dtype=str, quoting=3)
CA = CA[(CA.genome == "hg38") & CA.cell.isin(["293", "HEK293-T-REx"]) & CA.antigen.isin(list(S2T))]
for r in CA.itertuples():
    tf = S2T[r.antigen]; txt = f"{r.cdesc} {r.title}"; cell = "HEK293T" if re.search(r"293T|293-T(?!-REx)", txt, re.I) else ("HEK293 T-REx" if "REx" in str(r.cell) + txt else "HEK293")
    record(tf, "chipatlas", r.srx, r.title, f"{r.srx}.05.bed", f"https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{r.srx}.05.bed", cell, f"ChIP-Atlas peaks (MACS2 q < 1e-05), antigen {r.antigen}", "1 (per experiment)", "hg38",
           kind_hint="processed", extra="ChIP-Atlas reprocessed; q < 1e-05 is stricter than our q < 1e-2, so weaker peaks are absent")
print("ChIP-Atlas done", len(ROWS), flush=True)
# ---------------- GEO series
GEO = {  # series: (TFs, kind, sample-title filter or None)
    "GSE155541": (["CTCF"], "A shRNA knockdown RNA-seq", None), "GSE214777": (["EZH2"], "A knockdown RNA-seq", None), "GSE70914": (["WIZ"], "A siRNA knockdown RNA-seq", None),
    "GSE126919": (["ZNF143"], "A degron PRO-seq", None), "GSE172285": (["ZNF507"], "A knockout RNA-seq / ChIP", None),
    "GSE278192": (["CTCF"], "B", None), "GSE253697": (["CTCF"], "B", None), "GSE253694": (["CTCF"], "B", None), "GSE215326": (["CTCF"], "B", None), "GSE215323": (["CTCF"], "B", None), "GSE246314": (["CTCF"], "B", None), "GSE129548": (["CTCF"], "B", None),
    "GSE235011": (["EZH2"], "B CUT&RUN", None), "GSE235010": (["EZH2"], "B CUT&RUN", None), "GSE190172": (["EZH2"], "B CUT&RUN", None), "GSE214775": (["EZH2"], "B CUT&RUN", None), "GSE214774": (["EZH2"], "B CUT&RUN", None),
    "GSE102945": (["MBD3"], "B", None), "GSE290414": (["SETDB1"], "B", None), "GSE275351": (["SETDB1"], "B", None),
    "GSE76496": (["CTCF", "MAZ", "ZNF768"], "B GFP-tagged ChIP-seq (Schmitges 2016)", r"(?<![A-Za-z0-9])(CTCF|MAZ|ZNF768)(?![A-Za-z0-9])"),
    "GSE78099": (["ZNF282", "ZNF777", "ZNF79"], "B HA-tagged ChIP-exo (Imbeault 2017)", r"^(ZNF282|ZNF777|ZNF79)(?![0-9])"),
}
def soft(acc, targ, view="full"):
    return get(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ={targ}&form=text&view={view}").decode(errors="ignore").replace("\r", "")
def https(u): return re.sub(r"^ftp://", "https://", u.strip())
def build_of(t):
    m = re.findall(r"hg19|hg38|GRCh37|GRCh38|hg18", t, re.I); return "/".join(sorted({x.lower().replace("grch37", "hg19").replace("grch38", "hg38") for x in m})) or "not stated"
for gse, (tfs, kind, filt) in GEO.items():
    try:
        st = soft(gse, "self"); time.sleep(0.5); sm = soft(gse, "gsm"); time.sleep(0.5)
    except Exception as e:
        ROWS.append({"TF": ",".join(tfs), "source": "geo", "accession": gse, "status": f"failed to read GEO record: {e}", "date": TODAY}); continue
    title = (re.findall(r"!Series_title = (.*)", st) or [""])[0]
    for u in re.findall(r"!Series_supplementary_file = (.*)", st):
        u = https(u)
        if "/" not in u: continue
        fn = u.rsplit("/", 1)[1]
        if fn == "NONE": continue
        for tf in tfs[:1]: record(tf, "geo", gse, "series", fn, u, "see series", kind, "", build_of(st), extra=title[:150])
    for blk in sm.split("^SAMPLE = ")[1:]:
        gsm = blk.split()[0]; ti = (re.findall(r"!Sample_title = (.*)", blk) or [""])[0].strip()
        if filt and not re.search(filt, ti): continue
        org = " ".join(re.findall(r"!Sample_organism_ch1 = (.*)", blk))
        if "Homo sapiens" not in org: continue
        ch = " ".join(re.findall(r"!Sample_(?:characteristics_ch1|source_name_ch1) = (.*)", blk))
        cell = "HEK293T" if re.search(r"293T|293 T", ch + ti, re.I) else ("HEK293" if re.search(r"293", ch + ti) else "not stated in sample")
        lib = " ".join(re.findall(r"!Sample_library_strategy = (.*)", blk)); bld = build_of(blk)
        tfh = [t for t in tfs if re.search(r"(?<![A-Za-z0-9])(" + "|".join(SYN[t]) + r")(?![A-Za-z0-9])", ti)]; tf = (tfh or tfs)[0]
        for u in re.findall(r"!Sample_supplementary_file_\d+ = (.*)", blk):
            u = https(u)
            if "/" not in u: continue
            fn = u.rsplit("/", 1)[1]
            if fn == "NONE": continue
            if gsm in HAVE_GSM: have(tf, "geo", gse, f"{gsm} {ti}", fn, "", cell, f"{kind}; {lib}", "", bld, "held in XuLab/data"); continue
            record(tf, "geo", gse, f"{gsm} {ti}", fn, u, cell, f"{kind}; {lib}", "", bld, extra=title[:150])
    print(gse, len(ROWS), round(used[0] / 1e9, 2), "GB", flush=True)
# ---------------- held data marked "have"
HELD = {"CTCF": ["CTCF_HEK293_peaks.bed", "CTCF_HEK293T_GSE103651_peaks.bed", "CTCF_majority2of3.bed"], "ZNF282": ["ZNF282_HEK293_peaks.bed"], "MAZ": ["MAZ_HEK293_peaks.bed"], "ZIC2": ["ZIC2_HEK293_peaks.bed"],
        "ZNF777": ["ZNF777_HEK293_peaks.bed"], "ZBTB7A": ["ZBTB7A_HEK293_peaks.bed"], "SETDB1": ["SETDB1_HEK293_peaks.bed"]}
for tf, fs in HELD.items():
    for f in fs: have(tf, "xulab_data", "", "", f, f"{D}/{f}", "HEK293 / HEK293T", "ChIP peaks (held)", "", "hg38")
for f in sorted(glob.glob(f"{D}/chip_reps/*.bam")): have("", "xulab_data", "", "", os.path.basename(f), f, "HEK293", "ChIP replicate BAM (held)", "", "hg38")
# ---------------- curated target lists and KnockTF (subset of held tables to the panel; nothing downloaded)
os.makedirs(f"{OUT}/curated", exist_ok=True); CUR = []
co = pd.read_csv(f"{D}/external/tf_targets/collectri_omnipath.tsv", sep="\t"); do = pd.read_csv(f"{D}/external/tf_targets/dorothea_ABC_omnipath.tsv", sep="\t")
tr = pd.read_csv(f"{D}/external/tf_targets/trrust_rawdata.human.tsv", sep="\t", header=None, names=["source_genesymbol", "target_genesymbol", "mode", "pmid"])
for name, df in (("collectri", co), ("dorothea_ABC", do), ("trrust", tr)):
    sub = df[df.source_genesymbol.isin(list(S2T))].copy(); sub.insert(0, "panel_TF", sub.source_genesymbol.map(S2T)); p = f"{OUT}/curated/{name}_panel_TFs.tsv"; sub.to_csv(p, sep="\t", index=False)
    have("", "curated", name, "", os.path.basename(p), p, "literature (many cell types)", "curated TF-target list, subset to panel", "", "", "subset of data/external/tf_targets (downloaded 2026-11-11)")
    for tf, g in sub.groupby("panel_TF"):
        row = {"list": name, "TF": tf, "targets": g.target_genesymbol.nunique()}
        if name == "dorothea_ABC" and "dorothea_level" in g: row.update({f"level {L}": int((g.dorothea_level.astype(str).str.contains(L)).sum()) for L in "ABC"})
        CUR.append(row)
pd.DataFrame(CUR).to_csv(f"{OUT}/curated/curated_counts_per_TF.tsv", sep="\t", index=False)
os.makedirs(f"{OUT}/knocktf", exist_ok=True); kp = f"{OUT}/knocktf/knocktf_v2_panel_TFs.tsv"; n = 0
with open(f"{D}/external/knocktf/knocktf_v2_main_human.txt") as fi, open(kp, "w") as fo:
    h = fi.readline(); fo.write(h)
    for line in fi:
        if line.split("\t", 2)[1] in S2T: fo.write(line); n += 1
have("", "knocktf", "KnockTF 2.0", "", os.path.basename(kp), kp, "not in table (site unreachable 2026-12-11)", "knockdown/knockout DE table, subset to panel", "", "", f"{n} rows; subset of data/external/knocktf (downloaded 2026-11-11)")
M = pd.DataFrame(ROWS); M.to_csv(f"{OUT}/manifest.tsv", sep="\t", index=False)
print(M.status.str.replace(r"\(.*", "", regex=True).value_counts().to_string()); print("downloaded GB", round(used[0] / 1e9, 3)); print("done")
