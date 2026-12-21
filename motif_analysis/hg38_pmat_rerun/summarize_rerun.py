"""Compare the original (hg19-coordinate) and hg38-lifted de novo motif runs.

Both runs were ranked the same way (rank_motifs.sbatch: candidates = HOMER de
novo + STREME, scored by AUROC on the TF's own hg38 binding bins vs OCR-matched
background; TOMTOM vs merged H12 + JASPAR + Codebook DB; artifact flags).

Own-motif recovery: a candidate whose TOMTOM match (q <= 0.05) is the TF's own
motif in the DB. target_rank = its position in the AUROC ranking (1 = best).
Novel candidate: best-AUROC candidate with pass == True, AUROC >= MIN_AUROC and
no DB match at q <= 0.05. Old vs new novel candidates are compared with TOMTOM
(q <= 0.05 = same motif).
"""
import os
import subprocess
import sys

import pandas as pd


def md(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return "```\n" + df.to_string(index=index) + "\n```"

OUT = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/motif_pmat_hg38"
DB = "/work/users/d/y/dyy12/XuLab/motif_analysis/cache/motifdb/merged_human_motifs.meme"
TOMTOM = "/nas/longleaf/rhel9/apps/meme/5.5.7/bin/tomtom"
MIN_AUROC = float(os.environ.get("MIN_AUROC", 0.60))
RUNS = {"old_hg19": f"{OUT}/ranked_old_hg19", "new_hg38": f"{OUT}/ranked"}
TFS = ("rbbp4 xpa rbbp7 znf507 nme2 mbd3 znf703 glyr1 safb mtf2 hoxb9 flywch1 dr1 pa2g4 znf512b "
       "znf644 znf367 ezh2 srcap stag2 wiz znf777 znf746 champ1 pogk thap6 zufsp dnmt1 znf512 "
       "zbtb43 adnp trafd1 zbtb40 sox12 akap8l znf581 neurod4 nr1d2 hp1 znf606 znf79 pcgf6 "
       "znf503 setdb1 hoxc4").split()

names = {}
for line in open(DB):
    if line.startswith("MOTIF"):
        p = line.split()
        names[p[1]] = (p[2] if len(p) > 2 else p[1])


def tf_of(target):
    src, _, rest = target.partition("|")
    nm = names.get(target, rest)
    base = (rest if src in ("h12", "cdbk") else nm).split(".")[0].split("_")[0]
    return base.upper()


own_in_db = {t: any(tf_of(k) == t.upper() for k in names) for t in TFS}


def load(run_dir, tf):
    d = os.path.join(run_dir, tf)
    f = os.path.join(d, f"{tf}.ranked_annotated.tsv")
    if not os.path.isfile(f):
        f = os.path.join(d, f"{tf}.ranked_motifs.tsv")
    if not os.path.isfile(f):
        return None, None
    r = pd.read_csv(f, sep="\t")
    r = r.sort_values("auroc", ascending=False).reset_index(drop=True)
    r["auroc_rank"] = r.index + 1
    tt = os.path.join(d, "tomtom", "tomtom.tsv")
    t = pd.read_csv(tt, sep="\t", comment="#") if os.path.isfile(tt) else pd.DataFrame(
        columns=["Query_ID", "Target_ID", "q-value"])
    t = t[t["q-value"] <= 0.05].copy()
    t["target_tf"] = t.Target_ID.map(tf_of)
    return r, t


rows, novel = [], {}
for run, rd in RUNS.items():
    for tf in TFS:
        r, t = load(rd, tf)
        if r is None:
            rows.append(dict(run=run, TF=tf, n_candidates=0))
            continue
        own = t[t.target_tf == tf.upper()]
        hit = r[r.motif_id.isin(own.Query_ID)]
        matched = set(t.Query_ID)
        ok = r[~r.motif_id.isin(matched) & (r.auroc >= MIN_AUROC)]
        if "pass" in r.columns:
            ok = ok[ok["pass"].astype(str).str.lower() == "true"]
        top = ok.head(1)
        rows.append(dict(run=run, TF=tf, n_candidates=len(r), best_auroc=r.auroc.iloc[0],
                         own_motif_in_db=own_in_db[tf], own_recovered=len(hit) > 0,
                         target_rank=int(hit.auroc_rank.min()) if len(hit) else None,
                         target_auroc=float(hit.auroc.max()) if len(hit) else None,
                         top_motif=r.name.iloc[0] if "name" in r.columns else r.motif_id.iloc[0],
                         top_match=(t[t.Query_ID == r.motif_id.iloc[0]].sort_values("q-value").target_tf.head(1).tolist() or ["-"])[0],
                         novel_id=top.motif_id.iloc[0] if len(top) else None,
                         novel_name=(top.name.iloc[0] if "name" in top.columns else top.motif_id.iloc[0]) if len(top) else None,
                         novel_auroc=float(top.auroc.iloc[0]) if len(top) else None,
                         novel_rank=int(top.auroc_rank.iloc[0]) if len(top) else None))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/summary_per_tf_old_vs_new.tsv", sep="\t", index=False, float_format="%.3f")

# old vs new novel motif identity via TOMTOM
cmp = []
for tf in TFS:
    o = res[(res.run == "old_hg19") & (res.TF == tf)].iloc[0]
    n = res[(res.run == "new_hg38") & (res.TF == tf)].iloc[0]
    oid, nid = o.get("novel_id"), n.get("novel_id")
    status, q = None, None
    if pd.notna(oid) and pd.notna(nid):
        tdir = f"{OUT}/compare_tomtom/{tf}"
        os.makedirs(tdir, exist_ok=True)
        subprocess.run([TOMTOM, "-no-ssc", "-oc", tdir, "-verbosity", "1", "-min-overlap", "5",
                        "-dist", "pearson", "-thresh", "1", "-m", str(oid),
                        f"{RUNS['old_hg19']}/{tf}/candidates.meme", f"{RUNS['new_hg38']}/{tf}/candidates.meme"],
                       check=False)
        f = f"{tdir}/tomtom.tsv"
        tt = pd.read_csv(f, sep="\t", comment="#") if os.path.isfile(f) else pd.DataFrame()
        tt = tt[tt.Target_ID == nid] if len(tt) else tt
        q = float(tt["q-value"].min()) if len(tt) else 1.0
        status = "survived" if q <= 0.05 else "replaced"
    elif pd.notna(oid):
        status = "disappeared"
    elif pd.notna(nid):
        status = "new"
    cmp.append(dict(TF=tf, old=o.get("novel_name"), old_auroc=o.get("novel_auroc"),
                    new=n.get("novel_name"), new_auroc=n.get("novel_auroc"), status=status, tomtom_q=q))
cmp = pd.DataFrame(cmp)
cmp.to_csv(f"{OUT}/novel_candidates_old_vs_new.tsv", sep="\t", index=False, float_format="%.3g")

with open(f"{OUT}/summary_old_vs_new.md", "w") as fh:
    piv = res.pivot(index="TF", columns="run", values=["own_recovered", "target_rank", "best_auroc"])
    fh.write("# De novo motifs: original hg19-coordinate run vs hg38-lifted rerun\n\n")
    fh.write(f"Novel = best-AUROC candidate with pass=True, AUROC >= {MIN_AUROC}, no DB match (q<=0.05).\n\n")
    fh.write("## Own-motif recovery (TFs with an own motif in H12/JASPAR/Codebook)\n\n")
    fh.write(md(piv[piv.index.isin([t for t in TFS if own_in_db[t]])]) + "\n\n")
    fh.write("## Novel candidates\n\n" + md(cmp, index=False) + "\n")
print(res.to_string())
print(cmp.to_string())
