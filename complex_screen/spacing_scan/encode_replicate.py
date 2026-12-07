#!/usr/bin/env python3
"""Independent replication of `candidate` spacing arrangements in ENCODE ChIP-seq (SPEC.md item 6).

For each pair with a candidate arrangement: ENCODE TF ChIP-seq peak files (GRCh38, released, IDR thresholded)
for both TFs in the same cell line. In each such cell line, the pair's co-bound windows are built exactly as in
the 293T scan (anchor = fewer peaks, merged summit windows, repeat filter, local background, GC x CpG
stratified swap), and only the arrangement found in 293T is tested (fixed in advance; 2,000 permutations).
Replicated = fold >= 1.5 and Holm-adjusted p < 0.05 (Holm across every replication test of the run) in at
least one cell line. Then writes the final status columns and the Fig 4 spacing table.

  python encode_replicate.py --run-dir RUN --cache encode_cache [--cpus 4]
Outputs: RUN/results/{encode_files.tsv, replication.tsv, hits_final.tsv, fig4_spacing.tsv}
"""
import argparse
import json
import multiprocessing as mp
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_pairs as sp  # noqa: E402
import spacing_lib as sl  # noqa: E402

ENC = "https://www.encodeproject.org"
OUTPUT_TYPES = ["conservative IDR thresholded peaks", "IDR thresholded peaks", "optimal IDR thresholded peaks"]
N_PERM, MIN_FOLD, ALPHA = 2000, 1.5, 0.05
ALIAS = {"HP1": ["CBX1", "CBX3", "CBX5"]}


def encode_files(tf):
    out = []
    for target in ALIAS.get(tf, [tf]):
        url = (f"{ENC}/search/?type=File&assay_title=TF+ChIP-seq&assembly=GRCh38&status=released&file_format=bed"
               f"&target.label={target}&format=json&limit=all"
               "&field=accession&field=output_type&field=biosample_ontology.term_name&field=href&field=dataset")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=60) as r:
                g = json.load(r).get("@graph", [])
        except Exception:
            g = []
        for f in g:
            if f.get("output_type") in OUTPUT_TYPES:
                out.append(dict(tf=tf, target=target, accession=f["accession"], output_type=f["output_type"],
                                cell=f.get("biosample_ontology", {}).get("term_name", ""), href=f["href"],
                                dataset=f.get("dataset", "")))
    return out


def pick(files):
    """one file per (tf, cell): conservative > IDR > optimal, then accession order"""
    if not len(files):
        return files
    files = files.assign(r=files.output_type.map({t: i for i, t in enumerate(OUTPUT_TYPES)}))
    return files.sort_values(["tf", "cell", "r", "accession"]).drop_duplicates(["tf", "cell"]).drop(columns="r")


def fetch(row, cache):
    p = Path(cache) / f"{row.accession}.bed.gz"
    if not p.exists():
        urllib.request.urlretrieve(ENC + row.href, p)
    return p


def rep_job(args):
    cfg, pair, a, b, cell, fa_path, fb_path, hits, motifs = args
    g, rep = sp.genome(cfg), sp.repeats(cfg)
    sets, info = sl.pair_regions(sl.read_peaks(fa_path), sl.read_peaks(fb_path), g, rep)
    out = []
    seqs = sl.fetch_masked(sets["cobound"], g)[0] if sets else []
    if not seqs:
        return [dict(pair=pair, cell=cell, _i=h["_i"], enc_windows=0, enc_n_both=0) for h in hits]
    bg, stt = sl.local_bg(seqs), sl.strata(seqs)
    db = sp.motif_db(cfg)
    fams = sorted({h["family_a"] for h in hits} | {h["family_b"] for h in hits})
    cores = {f: sl.trim(db[motifs[f]]) for f in fams}
    hh = {f: sl.scan(seqs, c, bg, cfg["scan_p"]) for f, c in cores.items()}
    for h in hits:
        fa, fb = h["family_a"], h["family_b"]
        d = sl.SpacingData(hh[fa], hh[fb], len(cores[fa]), len(cores[fb]), stt, self_pair=(fa == fb))
        r = dict(pair=pair, cell=cell, _i=h["_i"], enc_windows=len(seqs), enc_n_both=d.n)
        if d.n:
            o, mu, p = d.test_one(h["orientation"], int(h["gap"]), N_PERM, seed=7)
            r.update(enc_observed=o, enc_expected=round(mu, 2), enc_fold=round(o / mu, 3) if mu else np.nan, enc_p=p)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cpus", type=int, default=1)
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    cfg = sp.cfg_of(run)
    res = run / "results"
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    hits = pd.read_csv(res / "hits.tsv", sep="\t")
    mot = pd.read_csv(run / "motifs.tsv", sep="\t")
    pairs = pd.read_csv(run / "pairs.tsv", sep="\t").set_index("pair")
    hits["_i"] = np.arange(len(hits))
    cand = hits[hits.status == "candidate"]
    tfs = sorted(set(pairs.loc[cand.pair.unique(), "tf_a"]) | set(pairs.loc[cand.pair.unique(), "tf_b"]))
    files = pick(pd.DataFrame([f for t in tfs for f in encode_files(t)]))
    files.to_csv(res / "encode_files.tsv", sep="\t", index=False)
    print(f"ENCODE files for {files.tf.nunique() if len(files) else 0} of {len(tfs)} TFs", flush=True)

    jobs = []
    for p, g in cand.groupby("pair"):
        ta, tb = pairs.at[p, "tf_a"], pairs.at[p, "tf_b"]
        fa, fb = files[files.tf == ta], files[files.tf == tb]
        for cell in sorted(set(fa.cell) & set(fb.cell)):
            ra, rb = fa[fa.cell == cell].iloc[0], fb[fb.cell == cell].iloc[0]
            jobs.append((cfg, p, ta, tb, cell, fetch(ra, a.cache), fetch(rb, a.cache),
                         g[["_i", "family_a", "family_b", "orientation", "gap"]].to_dict("records"),
                         dict(mot[mot.pair == p][["family", "motif"]].values)))
    sp.genome(cfg), sp.repeats(cfg)
    with mp.get_context("fork").Pool(a.cpus) as pool:
        rep = pd.DataFrame([r for part in pool.map(rep_job, jobs) for r in part]) if jobs else pd.DataFrame()
    if len(rep) and "enc_p" in rep:
        t = rep[rep.enc_p.notna()].sort_values("enc_p")
        m = len(t)
        rep["enc_p_holm"] = np.nan
        rep.loc[t.index, "enc_p_holm"] = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(t.enc_p)]))
        rep["replicated"] = (rep.enc_fold >= MIN_FOLD) & (rep.enc_p_holm < ALPHA)
    rep.to_csv(res / "replication.tsv", sep="\t", index=False)

    hits["encode_cells_tested"], hits["encode_replicated_in"] = "", ""
    if len(rep) and "replicated" in rep:
        for i, g in rep.groupby("_i"):
            hits.loc[hits._i == i, "encode_cells_tested"] = ";".join(sorted(g.cell[g.enc_n_both > 0]))
            hits.loc[hits._i == i, "encode_replicated_in"] = ";".join(sorted(g.cell[g.replicated]))
    tested = hits.encode_cells_tested != ""
    hits["final_status"] = np.where(hits.status != "candidate", hits.status,
                                    np.where(hits.encode_replicated_in != "", "supported_replicated",
                                             np.where(tested, "not_replicated", "candidate")))
    hits["evidence"] = np.where(hits.final_status == "supported_replicated", "replicated", "exploratory")
    hits.drop(columns="_i").to_csv(res / "hits_final.tsv", sep="\t", index=False)

    # Fig 4 spacing table, readable by paper_figures/figure4/pair_sheet/build_paper_table.py (--spacing)
    f4 = hits.assign(row_type="spacing_arrangement", spacing_status=hits.final_status,
                     spacing_orientation=hits.orientation, spacing_gap=hits.gap, spacing_fold=hits.fold,
                     spacing_q=hits.q_pair, spacing_best_fold=hits.fold,
                     spacing_arrangements=hits.family_a + "+" + hits.family_b + ":" + hits.orientation + ":" + hits.gap.astype(str),
                     spacing_emp_fdr=hits.emp_fdr, spacing_encode=hits.encode_replicated_in)
    cols = ["row_type", "pair", "spacing_status", "spacing_orientation", "spacing_gap", "spacing_fold", "spacing_q",
            "spacing_best_fold", "spacing_arrangements", "spacing_emp_fdr", "spacing_encode", "n_both", "observed",
            "null_mean", "group"]
    f4[cols].to_csv(res / "fig4_spacing.tsv", sep="\t", index=False)
    print(hits.final_status.value_counts().to_string())


if __name__ == "__main__":
    main()
