"""HOMER de novo summary for the motif-less TFs, old (hg19 coordinates) vs
hg38-lifted rerun, with the filters of old_denovo_novel_summary_hg19.md:

- motifs = homerMotifs.all.motifs; fold = target% / background% >= 1.5, target% >= 1.0
- dropped = TOMTOM match (q <= 0.05) to the Codebook artifact set, or best
  H12/Codebook match in a contaminant family (CTCF, NFY, YY1, SP/KLF, ETS;
  same patterns as flag_motif_artifacts.py)
- best motif = lowest p among the rest; call = known if its best TOMTOM hit in
  HOCOMOCO v12 + Codebook has q <= 0.05, else unmatched
- contaminant core flagged (kept): GC-box (GGGCGG/CCGCCC), CCAAT (CCAAT/ATTGG)
- novel TF = >= 1 kept, unmatched motif without a contaminant core
- old vs new best motif: TOMTOM (q <= 0.05) -> survived; else replaced;
  only old -> disappeared; only new -> new
Both runs are scored by this script, so the recomputed old column is the like-for-like baseline.
"""
import os
import re
import subprocess
import sys

import pandas as pd

X = "/work/users/d/y/dyy12/XuLab/motif_analysis"
OUT = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/motif_pmat_hg38"
MEME_BIN = "/nas/longleaf/rhel9/apps/meme/5.5.7/bin"
DB = f"{X}/cache/motifdb/merged_human_motifs.meme"
ART = f"{X}/cache/motifdb/codebook_artifacts.meme"
RUNS = {"old_hg19": f"{X}/motif_pmat", "new_hg38": OUT}
FAM = {"CTCF": r"^(CTCF|CTCFL|BORIS)\b", "NFY": r"^(NFYA|NFYB|NFYC|NFY)\b", "YY1": r"^(YY1|YY2)\b",
       "SP/KLF": r"^(SP\d+|KLF\d+)\b",
       "ETS": r"^(ETS\d*|ELK\d+|ELF\d+|ETV\d+|GABPA|FLI1|ERG|EHF|SPI[B1]?|FEV|ERF)\b"}
work = f"{OUT}/homer_summary"
os.makedirs(work, exist_ok=True)

TFS = []
for line in open(f"{OUT}/old_denovo_novel_summary_hg19.md"):
    p = [s.strip() for s in line.split("|")]
    if len(p) > 1 and re.fullmatch(r"[A-Z0-9]+", p[0]) and p[0] != "TF":
        TFS.append(p[0].lower())

# H12 + Codebook only (no JASPAR), as stated in the old summary
h12cb = f"{work}/h12_codebook.meme"
if not os.path.isfile(h12cb):
    with open(DB) as fh, open(h12cb, "w") as out:
        keep = True
        for line in fh:
            if line.startswith("MOTIF"):
                keep = line.split()[1].startswith(("h12|", "cdbk|"))
            if keep:
                out.write(line)


def tomtom(q, t, oc, thresh="0.1", extra=()):
    subprocess.run([f"{MEME_BIN}/tomtom", "-no-ssc", "-oc", oc, "-verbosity", "1", "-min-overlap", "5",
                    "-dist", "pearson", "-thresh", thresh, *extra, q, t], check=False)
    f = f"{oc}/tomtom.tsv"
    if not os.path.isfile(f) or os.path.getsize(f) == 0:
        return pd.DataFrame(columns=["Query_ID", "Target_ID", "q-value"])
    return pd.read_csv(f, sep="\t", comment="#")


def short(t):
    return t.split("|", 1)[-1].split(".")[0].split("_")[0]


def parse(homer_file):
    rows = []
    for i, line in enumerate((l for l in open(homer_file) if l.startswith(">")), 1):
        p = line[1:].rstrip("\n").split("\t")
        m = re.search(r"T:[\d.]+\(([\d.]+)%\),B:[\d.]+\(([\d.]+)%\)", p[5])
        tp, bp = float(m.group(1)), float(m.group(2))
        rows.append(dict(idx=i, consensus=p[0], logp=float(p[3]), target_pct=tp, bg_pct=bp,
                         fold=tp / bp if bp > 0 else float("inf")))
    return pd.DataFrame(rows)


def core(c):
    c = c.upper()
    if "GGGCGG" in c or "CCGCCC" in c:
        return "GC-box"
    if "CCAAT" in c or "ATTGG" in c:
        return "CCAAT"
    return "-"


res, best_ids = [], {}
for run, root in RUNS.items():
    for tf in TFS:
        hf = f"{root}/{tf}/homer/homerMotifs.all.motifs"
        if not os.path.isfile(hf) or os.path.getsize(hf) == 0:
            res.append(dict(run=run, TF=tf.upper(), status="no HOMER output"))
            continue
        d = parse(hf)
        wd = f"{work}/{run}/{tf}"
        os.makedirs(wd, exist_ok=True)
        meme = f"{wd}/homer_denovo.meme"
        subprocess.run([sys.executable, f"{X}/scripts/homer_motifs_to_meme.py", "--homer", hf, "--out", meme], check=True)
        ids = [l.split()[1] for l in open(meme) if l.startswith("MOTIF")]
        d["motif_id"] = ids
        tdb = tomtom(meme, h12cb, f"{wd}/tomtom_h12cb")
        tart = tomtom(meme, ART, f"{wd}/tomtom_artifacts")
        tdb = tdb[tdb["q-value"] <= 0.05].sort_values("q-value").drop_duplicates("Query_ID")
        art = set(tart.loc[tart["q-value"] <= 0.05, "Query_ID"])
        bm = tdb.set_index("Query_ID")
        d["match"] = d.motif_id.map(lambda m: short(bm.loc[m, "Target_ID"]) if m in bm.index else "-")
        d["match_q"] = d.motif_id.map(lambda m: float(bm.loc[m, "q-value"]) if m in bm.index else None)
        d["family"] = d.match.map(lambda t: next((f for f, rx in FAM.items() if re.search(rx, t.upper())), None))
        d["dropped"] = d.motif_id.isin(art) | d.family.notna()
        d["core"] = d.consensus.map(core)
        d["call"] = d.match.map(lambda m: "unmatched" if m == "-" else "known")
        d.to_csv(f"{wd}/motifs_annotated.tsv", sep="\t", index=False, float_format="%.4g")
        kept = d[~d.dropped & (d.fold >= 1.5) & (d.target_pct >= 1.0)].sort_values("logp")
        novel = bool(((kept.call == "unmatched") & (kept.core == "-")).any())
        row = dict(run=run, TF=tf.upper(), n_motifs=len(d), n_dropped=int(d.dropped.sum()),
                   n_kept=len(kept), novel_tf=novel)
        if len(kept):
            b = kept.iloc[0]
            best_ids[(run, tf)] = (meme, b.motif_id)
            row.update(status="ok", motif=b.consensus, logp=round(b.logp, 1),
                       target_bg=f"{b.target_pct:.1f}/{b.bg_pct:.1f}", fold=round(b.fold, 1), call=b.call,
                       best_match=b.match if b.call == "known" else "-",
                       match_q=b.match_q, core=b.core)
        else:
            row.update(status="none above fold")
        res.append(row)
res = pd.DataFrame(res)
res.to_csv(f"{OUT}/homer_best_motifs_old_vs_new.tsv", sep="\t", index=False)

cmp = []
for tf in TFS:
    o, n = best_ids.get(("old_hg19", tf)), best_ids.get(("new_hg38", tf))
    st, q = None, None
    if o and n:
        tt = tomtom(o[0], n[0], f"{work}/compare/{tf}", thresh="1", extra=("-m", o[1]))
        tt = tt[tt.Target_ID == n[1]]
        q = float(tt["q-value"].min()) if len(tt) else 1.0
        st = "survived" if q <= 0.05 else "replaced"
    elif o:
        st = "disappeared"
    elif n:
        st = "new"
    else:
        st = "none in either"
    g = lambda r: res[(res.run == r) & (res.TF == tf.upper())].iloc[0]
    cmp.append(dict(TF=tf.upper(), old_motif=g("old_hg19").get("motif"), old_call=g("old_hg19").get("call"),
                    new_motif=g("new_hg38").get("motif"), new_call=g("new_hg38").get("call"),
                    new_match=g("new_hg38").get("best_match"), new_core=g("new_hg38").get("core"),
                    new_fold=g("new_hg38").get("fold"), status=st, tomtom_q=q,
                    novel_old=g("old_hg19").get("novel_tf"), novel_new=g("new_hg38").get("novel_tf")))
cmp = pd.DataFrame(cmp)
cmp.to_csv(f"{OUT}/homer_best_motif_survival.tsv", sep="\t", index=False, float_format="%.3g")
with_out = {r: int((res[(res.run == r)].status != "no HOMER output").sum()) for r in RUNS}
nov = {r: int(res[(res.run == r)].novel_tf.fillna(False).sum()) for r in RUNS}
print(cmp.to_string(index=False))
print("TFs with HOMER output:", with_out, " novel TFs:", nov)
print("status counts:", cmp.status.value_counts().to_dict())
