#!/usr/bin/env python3
"""TF-pair motif spacing / orientation scan on HEK293T peaks (SPEC.md). Adapted from Yutian's scan_hpc.py.

  prepare  pick the run's pairs (frozen v2 candidates + a depth-matched control set), count windows, job list
  scan     one SLURM array task = one slice of one pair's family x family combinations
  status   finished / missing tasks
  merge    within-pair BH, decoy calibration, peak shape, single-TF artefact check, tandem flag, output tables

  python scan_pairs.py prepare --run-dir RUN --motifs motifs_all3081.tsv --candidates candidates_frozen_v2.tsv \
      --all-pairs candidates_all3081.tsv --triple pair_funnel_v2_20261120_triple.tsv \
      --peaks-dir PEAKS --genome hg38.fa --repeats rmsk.txt.gz --homer known.motifs --meme HOCOMOCOv11.meme
  python scan_pairs.py scan --run-dir RUN --task-id N --cpus 4
  python scan_pairs.py merge --run-dir RUN --cpus 4
All paths go into RUN/config.json at prepare; nothing is hard-coded.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, fisher_exact, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spacing_lib as sl  # noqa: E402

SPEC = dict(  # frozen in SPEC.md before the run; any change needs a new SPEC version
    scan_p=1e-3, n_perm=500, gap_lo=1, gap_hi=29, fdr=0.05, min_obs=10, min_fold=1.5, min_contrast=1.5,
    emp_fdr_max=0.1, min_decoy_combos=30, decoy_every=4, strata_nboth=[0, 300, 1000, 3000, 10**7],
    keep_p=1e-2, single_tf_perm=1000, single_tf_max=10_000, artefact_fold=1.2, artefact_p=0.05,
    n_controls=300, control_seed=20261207, control_bins=10, target_minutes=60, job_cpus=4)
SEC_PER_WINDOW, SEC_FIXED = 6e-4, 0.03   # core-seconds per combination ~ a * windows + b (her local timing x 1.3)


def cfg_of(run):
    return json.loads((Path(run) / "config.json").read_text())


# ------------------------------------------------------------------ shared loaders (cached per process)
_C = {}


def genome(cfg):
    if "genome" not in _C:
        _C["genome"] = sl.Genome(cfg["genome"])
    return _C["genome"]


def repeats(cfg):
    if "repeats" not in _C:
        _C["repeats"] = sl.load_repeats(cfg["repeats"])
    return _C["repeats"]


def peaks(cfg, tf):
    key = ("pk", tf)
    if key not in _C:
        _C[key] = sl.read_peaks(Path(cfg["peaks_dir"]) / cfg["peak_pattern"].format(tf=tf))
    return _C[key]


def motif_db(cfg):
    if "db" not in _C:
        db = sl.read_homer(cfg["homer"])
        db.update({k: v for k, v in sl.read_meme(cfg["meme"]).items() if k not in db})
        _C["db"] = db
    return _C["db"]


def regions(cfg, a, b):
    return sl.pair_regions(peaks(cfg, a), peaks(cfg, b), genome(cfg), repeats(cfg))


# ------------------------------------------------------------------ prepare
def count_job(args):
    cfg, a, b = args
    sets, info = regions(cfg, a, b)
    return dict(pair=f"{a}-{b}", cobound_windows=len(sets["cobound"]) if sets else 0,
                peaks_a=len(peaks(cfg, a)), peaks_b=len(peaks(cfg, b)), **info)


def cmd_prepare(a):
    run = Path(a.run_dir).resolve()
    for d in ("chunks", "logs", "results"):
        (run / d).mkdir(parents=True, exist_ok=True)
    cfg = dict(SPEC, motifs=a.motifs, candidates=a.candidates, all_pairs=a.all_pairs, triple=a.triple,
               peaks_dir=a.peaks_dir, peak_pattern=a.peak_pattern, genome=a.genome, repeats=a.repeats,
               homer=a.homer, meme=a.meme, created=time.strftime("%Y-%m-%d %H:%M"))
    cfg = {k: (str(Path(v).resolve()) if k in ("motifs", "candidates", "all_pairs", "triple", "peaks_dir", "genome",
                                                 "repeats", "homer", "meme") else v) for k, v in cfg.items()}
    for k in ("motifs", "candidates", "all_pairs", "triple", "peaks_dir", "genome", "repeats", "homer", "meme"):
        if not Path(cfg[k]).exists():
            sys.exit(f"missing {k}: {cfg[k]}")
    mot = pd.read_csv(cfg["motifs"], sep="\t")
    allp = pd.read_csv(cfg["all_pairs"], sep="\t")
    cand = pd.read_csv(cfg["candidates"], sep="\t")
    tri = pd.read_csv(cfg["triple"], sep="\t")
    cand_set = set(cand.loc[cand.candidate.astype(str) == "True", "pair"])
    struct = cand.af3_5seed_final.isin(["strong", "weak"]) | cand.boltz_tier.isin(["strong", "weak"])
    struct_set = cand_set & set(cand.loc[struct, "pair"])
    if a.scope == "structural":  # user 2026-12-07: only v2 pairs with AF3 5-seed or Boltz support (strong/weak)
        unsupported = cand_set - struct_set
        cand_set = struct_set
    known = set(allp.loc[allp.known.astype(str) == "True", "pair"]) if "known" in allp else set()
    nfam = mot.groupby("pair").size()
    allp["n_families"] = allp.pair.map(nfam).fillna(0).astype(int)

    tfs = sorted(set(allp.tf_a) | set(allp.tf_b))
    nopk = [t for t in tfs if len(peaks(cfg, t)) == 0]
    todo = allp[~allp.tf_a.isin(nopk) & ~allp.tf_b.isin(nopk)]
    if a.scope == "structural":  # only the pairs that can enter this run
        need = cand_set | unsupported | set((a.extra_pairs or "").split(","))
        todo = todo[todo.pair.isin(need)]
    print(f"TFs without peaks (skipped): {', '.join(nopk)}; counting windows for {len(todo)} pairs", flush=True)
    for t in tfs:  # warm the cache before forking
        peaks(cfg, t)
    genome(cfg), repeats(cfg)
    with mp.get_context("fork").Pool(a.cpus) as pool:
        cnt = pd.DataFrame(pool.map(count_job, [(cfg, r.tf_a, r.tf_b) for r in todo.itertuples()], chunksize=20))
    allp = allp.merge(cnt, on="pair", how="left")
    allp["group"] = np.where(allp.pair.isin(cand_set), "candidate", "")
    allp["triple"] = allp.pair.isin(set(tri.pair))
    allp["triple_strong"] = allp.pair.isin(set(tri.loc[tri.af3_5seed == "strong", "pair"]))

    # depth-matched controls: pairs below 0.75 (best_pct), not candidates, not known, same testability rules;
    # matched to the candidates' distribution of co-bound windows (deciles of log10), fixed seed
    ok = (allp.n_families >= 2) & (allp.cobound_windows >= 1)
    if a.scope == "structural":  # comparison: v2 candidates without structural support, matched 1:1 per bin
        c_pool = allp[ok & allp.pair.isin(unsupported)].copy()
    else:
        c_pool = allp[ok & (allp.best_pct < 0.75) & ~allp.pair.isin(cand_set) & ~allp.pair.isin(known)].copy()
    c_ref = allp[ok & (allp.group == "candidate")]
    edges = np.quantile(np.log10(c_ref.cobound_windows), np.linspace(0, 1, SPEC["control_bins"] + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_of = lambda x: np.clip(np.searchsorted(edges, np.log10(x), side="right") - 1, 0, SPEC["control_bins"] - 1)
    c_pool["bin"] = bin_of(c_pool.cobound_windows)
    rng = np.random.default_rng(SPEC["control_seed"])
    ref_bins = np.bincount(bin_of(c_ref.cobound_windows), minlength=SPEC["control_bins"])
    picked = []
    for k in range(SPEC["control_bins"]):
        n_k = int(ref_bins[k]) if a.scope == "structural" else SPEC["n_controls"] // SPEC["control_bins"]
        g = c_pool[c_pool.bin == k].pair.to_numpy()
        picked += list(rng.choice(g, size=min(n_k, len(g)), replace=False))
    allp.loc[allp.pair.isin(picked), "group"] = "control"
    extra = [x for x in (a.extra_pairs or "").split(",") if x]  # positive-control pairs (not in any comparison)
    allp.loc[allp.pair.isin(extra) & (allp.group == ""), "group"] = "positive_control"
    run_pairs = allp[(allp.group != "") & ok].copy()
    allp.to_csv(run / "pairs_all3081.tsv", sep="\t", index=False)
    run_pairs.to_csv(run / "pairs.tsv", sep="\t", index=False)
    untest = allp[(allp.group == "candidate") & ~ok]
    print(f"candidates {int((allp.group == 'candidate').sum())}: testable {int((run_pairs.group == 'candidate').sum())} "
          f"(untestable {len(untest)}: no peaks, no co-bound window, or < 2 motif families); controls {len(picked)}")

    jobs = []
    m = mot[mot.pair.isin(run_pairs.pair)]
    m.to_csv(run / "motifs.tsv", sep="\t", index=False)
    for r in run_pairs.itertuples():
        n = r.n_families
        total = n * (n + 1) // 2
        sec = (SEC_PER_WINDOW * r.cobound_windows + SEC_FIXED) * (1 + 1 / SPEC["decoy_every"])
        size = max(10, int(SPEC["target_minutes"] * 60 * SPEC["job_cpus"] / sec))
        for s in range(0, total, size):
            e = min(s + size, total)
            jobs.append(dict(task=len(jobs), pair=r.pair, a=r.tf_a, b=r.tf_b, group=r.group, n_families=n,
                             cobound_windows=r.cobound_windows, combo_start=s, combo_end=e,
                             est_core_hours=round((e - s) * sec / 3600, 3)))
    jobs = pd.DataFrame(jobs)
    jobs.to_csv(run / "jobs.tsv", sep="\t", index=False)
    cfg["n_jobs"] = len(jobs)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"jobs {len(jobs)}; combinations {int((jobs.combo_end - jobs.combo_start).sum()):,}; "
          f"estimated {jobs.est_core_hours.sum():.0f} core-hours")


# ------------------------------------------------------------------ scan
_W = {}


def profile_rows(d, w, obs, mean, pperm, lab):
    """per-test rows for gaps 0..29 (gap 0 kept only for the peak-shape profile; not callable)"""
    centres = np.arange(sl.GAP_MIN + sl.TOL, sl.GAP_MAX - sl.TOL + 1)
    keep = (centres >= 0) & (centres <= SPEC["gap_hi"])
    q0 = np.clip(mean / d.n, 1e-9, 1 - 1e-9)
    p = binom.sf(obs - 1, d.n, q0)
    rows = []
    for o, name in enumerate(sl.ORIENTS):
        if d.self_pair and o == 2:
            continue
        for j in np.flatnonzero(keep):
            rows.append(dict(lab, orientation=name, gap=int(centres[j]), n_both=d.n, observed=int(obs[o, j]),
                             null_mean=round(float(mean[o, j]), 3), p=float(p[o, j]), p_perm=float(pperm[o, j]),
                             oi=o, ji=int(j)))
    df = pd.DataFrame(rows)
    df["fold"] = (df.observed / df.null_mean.clip(lower=1e-9)).round(3)
    return peak_shape(df)


def peak_shape(df):
    """hers: local maximum within +-2 bp and contrast = observed / median observed 3-8 bp away, same orientation"""
    df = df.copy()
    df["local_bg"], df["is_max"] = np.nan, False
    for _, g in df.groupby("orientation"):
        o, gaps = g.observed.to_numpy(), g.gap.to_numpy()
        far = (np.abs(gaps[:, None] - gaps[None, :]) >= 3) & (np.abs(gaps[:, None] - gaps[None, :]) <= 8)
        near = np.abs(gaps[:, None] - gaps[None, :]) <= 2
        df.loc[g.index, "local_bg"] = [np.median(o[f]) if f.any() else np.nan for f in far]
        df.loc[g.index, "is_max"] = [o[i] >= o[n].max() for i, n in enumerate(near)]
    df["contrast"] = (df.observed / np.maximum(df.local_bg, 1)).round(3)
    return df


def tandem_identity(w, rows, seqs, la, lb):
    """FIX-3: median identity at the arrangement's period over contributing regions, same-strand only"""
    out = []
    for r in rows.itertuples():
        if r.orientation not in ("AB_same", "BA_same"):
            out.append(np.nan)
            continue
        period = (la if r.orientation == "AB_same" else lb) + r.gap
        reg = np.flatnonzero(w[:, r.oi, r.ji])
        v = [sl.periodic_identity(seqs[i], [period]).get(period, np.nan) for i in reg]
        v = [x for x in v if x == x]
        out.append(float(np.median(v)) if v else np.nan)
    return out


def _work(k):
    i, j, idx = _W["combos"][k]
    fa, fb = _W["names"][i], _W["names"][j]
    ca, cb = _W["cores"][fa], _W["cores"][fb]
    d = sl.SpacingData(_W["hits"][fa], _W["hits"][fb], len(ca), len(cb), _W["strata"], self_pair=(fa == fb))
    summ = dict(pair=_W["pair"], family_a=fa, family_b=fb, decoy=False, n_both=d.n, n_tests=0)
    if d.n == 0:
        return [], [], [summ]
    lab = dict(pair=_W["pair"], family_a=fa, family_b=fb, core_a=sl.consensus(ca), core_b=sl.consensus(cb))
    seed = zlib.crc32(f"{_W['pair']}|{fa}|{fb}".encode())
    w, obs, mean, pperm = d.scan_all(SPEC["n_perm"], seed)
    rows = profile_rows(d, w, obs, mean, pperm, lab)
    summ["n_tests"] = int((rows.gap >= SPEC["gap_lo"]).sum())
    kept = rows[(rows.p <= SPEC["keep_p"]) & (rows.gap >= SPEC["gap_lo"])].copy()
    kept["tandem_id"] = tandem_identity(w, kept, _W["seqs"], len(ca), len(cb))
    dec, summs = [], [summ]
    if fa != fb and idx % SPEC["decoy_every"] == 0:
        dcore = sl.decoy(cb, seed=idx)
        hd = sl.scan(_W["seqs"], dcore, _W["bg"], SPEC["scan_p"])
        dd = sl.SpacingData(_W["hits"][fa], hd, len(ca), len(dcore), _W["strata"])
        ds = dict(pair=_W["pair"], family_a=fa, family_b=f"decoy:{fb}", decoy=True, n_both=dd.n, n_tests=0)
        if dd.n:
            dw, dobs, dmean, dpp = dd.scan_all(SPEC["n_perm"], seed ^ 1)
            drows = profile_rows(dd, dw, dobs, dmean, dpp, dict(lab, family_b=f"decoy:{fb}", core_b=sl.consensus(dcore)))
            ds["n_tests"] = int((drows.gap >= SPEC["gap_lo"]).sum())
            dec = drows[(drows.p <= SPEC["keep_p"]) & (drows.gap >= SPEC["gap_lo"])].to_dict("records")
        summs.append(ds)
    return kept.drop(columns=["oi", "ji"]).to_dict("records"), dec, summs


def cmd_scan(a):
    run = Path(a.run_dir).resolve()
    cfg = cfg_of(run)
    tid = a.task_id if a.task_id is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]) + int(os.environ.get("TASK_OFFSET", 0))
    done = run / "chunks" / f"task_{tid:05d}.done.json"
    if done.exists() and not a.force:
        print(f"task {tid} already done")
        return
    t0 = time.time()
    job = pd.read_csv(run / "jobs.tsv", sep="\t").set_index("task").loc[tid]
    mot = pd.read_csv(run / "motifs.tsv", sep="\t")
    mot = mot[mot.pair == job.pair].sort_values("family").reset_index(drop=True)
    names = list(mot.family)
    allc = list(itertools.combinations_with_replacement(range(len(names)), 2))
    combos = [(i, j, k) for k, (i, j) in enumerate(allc)][job.combo_start:job.combo_end]
    sets, rinfo = regions(cfg, job.a, job.b)
    seqs, win, n_m, n_p = sl.fetch_masked(sets["cobound"], genome(cfg))
    info = dict(task=int(tid), pair=job.pair, group=job.group, windows_after_repeat_filter=len(sets["cobound"]),
                dropped_masked=n_m, dropped_periodic=n_p, windows_scanned=len(seqs), combos=len(combos), **rinfo)
    kept, dec, summ = [], [], []
    if seqs:
        bg = sl.local_bg(seqs)
        db = motif_db(cfg)
        need = sorted({i for i, _, _ in combos} | {j for _, j, _ in combos})
        cores = {names[i]: sl.trim(db[mot.motif[i]]) for i in need}
        _W.update(pair=job.pair, names=names, combos=combos, cores=cores, seqs=seqs, bg=bg, strata=sl.strata(seqs),
                  hits={f: sl.scan(seqs, c, bg, SPEC["scan_p"]) for f, c in cores.items()})
        info["bg_gc"] = round(bg[1] * 2, 4)
        info["bg"] = [round(x, 6) for x in bg]
        n = a.cpus or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        if n > 1:
            with mp.get_context("fork").Pool(n) as pool:
                res = pool.map(_work, range(len(combos)), chunksize=4)
        else:
            res = [_work(k) for k in range(len(combos))]
        for k_, d_, s_ in res:
            kept += k_
            dec += d_
            summ += s_
    base = run / "chunks" / f"task_{tid:05d}"
    pd.DataFrame(kept).to_csv(f"{base}.tests.tsv.gz", sep="\t", index=False)
    pd.DataFrame(dec).to_csv(f"{base}.decoys.tsv.gz", sep="\t", index=False)
    pd.DataFrame(summ).to_csv(f"{base}.combos.tsv.gz", sep="\t", index=False)
    info.update(kept_tests=len(kept), decoy_rows=len(dec), seconds=round(time.time() - t0, 1))
    done.write_text(json.dumps(info))
    print(json.dumps(info))


# ------------------------------------------------------------------ status
def cmd_status(a):
    run = Path(a.run_dir).resolve()
    jobs = pd.read_csv(run / "jobs.tsv", sep="\t")
    done = {int(p.name[5:10]) for p in (run / "chunks").glob("task_*.done.json")}
    missing = [t for t in jobs.task if t not in done]
    print(f"{len(done)} of {len(jobs)} tasks finished; {len(missing)} missing")
    if missing:
        print("missing:", compress(missing))
    return missing


def compress(ids):
    out, start, prev = [], ids[0], ids[0]
    for x in ids[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if x is not None:
            start = prev = x
    return ",".join(out)


# ------------------------------------------------------------------ merge
def collapse(h):
    """hers: one row per peak; mirror orientations of a self pair are already one test; gaps within 2 bp merged"""
    keep = []
    for _, g in h.groupby(["pair", "family_a", "family_b", "orientation"]):
        taken = []
        for ix, r in g.sort_values("p").iterrows():
            if all(abs(r.gap - t) > 2 for t in taken):
                taken.append(r.gap)
                keep.append(ix)
    return h.loc[keep].sort_values("p")


def single_tf(args):
    """re-test hits of one pair in its A-only and B-only windows (same motifs, same background as co-bound)"""
    cfg, pair, a, b, bg, hits, motifs = args
    sets, _ = regions(cfg, a, b)
    db = motif_db(cfg)
    out = [dict(_i=h["_i"]) for h in hits]
    for name in ("a_only", "b_only"):
        win = sets[name] if sets else pd.DataFrame()
        if len(win) > SPEC["single_tf_max"]:
            win = win.sample(SPEC["single_tf_max"], random_state=zlib.crc32(f"{pair}|{name}".encode()) % 2**32)
        seqs = sl.fetch_masked(win, genome(cfg))[0] if len(win) else []
        if not seqs:
            for o in out:
                o.update({f"{name}_n_both": 0, f"{name}_fold": np.nan, f"{name}_p": np.nan})
            continue
        stt = sl.strata(seqs)
        need = sorted({h["family_a"] for h in hits} | {h["family_b"] for h in hits})
        cores = {f: sl.trim(db[motifs[f]]) for f in need}
        hh = {f: sl.scan(seqs, c, bg, SPEC["scan_p"]) for f, c in cores.items()}
        for k, h in enumerate(hits):
            fa, fb = h["family_a"], h["family_b"]
            d = sl.SpacingData(hh[fa], hh[fb], len(cores[fa]), len(cores[fb]), stt, self_pair=(fa == fb))
            if d.n == 0:
                out[k].update({f"{name}_n_both": 0, f"{name}_fold": np.nan, f"{name}_p": np.nan})
                continue
            o, mu, p = d.test_one(h["orientation"], int(h["gap"]), SPEC["single_tf_perm"], seed=1)
            out[k].update({f"{name}_n_both": d.n, f"{name}_fold": round(o / mu, 3) if mu else np.nan, f"{name}_p": p})
    return out


def cmd_merge(a):
    run = Path(a.run_dir).resolve()
    cfg = cfg_of(run)
    missing = cmd_status(a)
    if missing and not a.allow_missing:
        sys.exit("some tasks are missing; rerun them or pass --allow-missing")
    out = run / "results"
    infos = pd.DataFrame([json.loads(p.read_text()) for p in sorted((run / "chunks").glob("task_*.done.json"))])
    def read_one(p):
        try:
            return pd.read_csv(p, sep="\t")
        except pd.errors.EmptyDataError:  # a task with no rows writes an empty gzip
            return None
    read = lambda kind: pd.concat([x for x in (read_one(p) for p in sorted((run / "chunks").glob(f"task_*.{kind}.tsv.gz")))
                                   if x is not None and len(x)], ignore_index=True)
    tests, dec, combos = read("tests"), read("decoys"), read("combos")
    pairs = pd.read_csv(run / "pairs.tsv", sep="\t")
    mot = pd.read_csv(run / "motifs.tsv", sep="\t")

    # within-pair BH (SPEC item 5): m = all callable tests of the pair (gap 1..29, every combination)
    m_pair = combos[~combos.decoy].groupby("pair").n_tests.sum()
    tests = tests.sort_values(["pair", "p"]).reset_index(drop=True)
    tests["rank"] = tests.groupby("pair").cumcount() + 1
    tests["m_pair"] = tests.pair.map(m_pair)
    tests["q_pair"] = tests.p * tests.m_pair / tests["rank"]
    tests["q_pair"] = tests.groupby("pair").q_pair.transform(lambda x: np.minimum.accumulate(x[::-1])[::-1]).clip(upper=1)
    cut = tests[tests.q_pair < SPEC["fdr"]].groupby("pair").p.max()
    capped = cut[cut >= 0.9 * SPEC["keep_p"]]
    if len(capped):
        print(f"NOTE: BH cutoff reached keep_p in {len(capped)} pairs (conservative there)")
    shape = lambda x: (x.observed >= SPEC["min_obs"]) & (x.fold >= SPEC["min_fold"]) & x.is_max.astype(bool) & \
        (x.contrast >= SPEC["min_contrast"])
    tests["p_cut"] = tests.pair.map(cut).fillna(0)
    dec["p_cut"] = dec.pair.map(cut).fillna(0)
    sig = lambda x: (x.p <= x.p_cut) & shape(x)

    # decoy calibration by n_both range (classes fixed in SPEC)
    br = SPEC["strata_nboth"]
    klass = lambda x: pd.cut(x.n_both, br).astype(str)
    idx = pd.Index([str(i) for i in pd.IntervalIndex.from_breaks(br)], name="class")
    cal = pd.DataFrame(index=idx)
    rc, dc = combos[~combos.decoy & (combos.n_tests > 0)], combos[combos.decoy & (combos.n_tests > 0)]
    cal["real_combos"] = rc.groupby(klass(rc)).size().reindex(idx).fillna(0).astype(int)
    cal["real_tests"] = rc.groupby(klass(rc)).n_tests.sum().reindex(idx).fillna(0)
    cal["decoy_combos"] = dc.groupby(klass(dc)).size().reindex(idx).fillna(0).astype(int)
    cal["decoy_tests"] = dc.groupby(klass(dc)).n_tests.sum().reindex(idx).fillna(0)
    passing, dpass = tests[sig(tests)], dec[sig(dec)]
    cal["real_pass"] = passing.groupby(klass(passing)).size().reindex(idx).fillna(0).astype(int)
    cal["decoy_pass"] = dpass.groupby(klass(dpass)).size().reindex(idx).fillna(0).astype(int)
    cal["expected_false"] = (cal.decoy_pass / cal.decoy_tests.replace(0, np.nan) * cal.real_tests).round(1)
    cal["class_fdr"] = (cal.expected_false / cal.real_pass.replace(0, np.nan)).clip(upper=1).round(3)
    cal["calibrated"] = cal.decoy_combos >= SPEC["min_decoy_combos"]
    cal.to_csv(out / "null_calibration.tsv", sep="\t")
    print(cal.to_string())

    hits = collapse(passing).reset_index(drop=True)
    hits["cls"] = klass(hits)
    hits["emp_fdr"] = np.nan
    dshape = dec[shape(dec)]
    for c_, hs in hits.groupby("cls"):
        if cal.at[c_, "decoy_tests"] == 0:
            continue
        rp = np.sort(passing.p[klass(passing) == c_].to_numpy())
        dp = np.sort(dshape.p[klass(dshape) == c_].to_numpy())
        hp = np.sort(hs.p.unique())
        scale = cal.at[c_, "real_tests"] / cal.at[c_, "decoy_tests"]
        ef = np.searchsorted(dp, hp, side="right") * scale / np.maximum(np.searchsorted(rp, hp, side="right"), 1)
        ef = np.minimum(np.minimum.accumulate(ef[::-1])[::-1], 1)
        hits.loc[hs.index, "emp_fdr"] = hs.p.map(dict(zip(hp, ef.round(4))))
    hits["calibrated"] = hits.cls.map(cal.calibrated).astype(bool)

    # single-TF artefact check (hers, step 7 rule) for every hit
    hits["_i"] = hits.index
    bgs = {p: b for p, b in zip(infos.pair, infos.get("bg", [None] * len(infos))) if isinstance(b, list)}
    pinfo = pairs.set_index("pair")
    jobs = [(cfg, p, pinfo.at[p, "tf_a"], pinfo.at[p, "tf_b"], bgs[p],
             g[["_i", "family_a", "family_b", "orientation", "gap"]].to_dict("records"),
             dict(mot[mot.pair == p][["family", "motif"]].values)) for p, g in hits.groupby("pair")]
    genome(cfg), repeats(cfg)
    with mp.get_context("fork").Pool(a.cpus or 1) as pool:
        res = pool.map(single_tf, jobs)
    for part in res:
        u = pd.DataFrame(part).set_index("_i")
        for c in u.columns:
            hits.loc[u.index, c] = u[c]
    enr = lambda pre: (hits[f"{pre}_fold"] >= SPEC["artefact_fold"]) & (hits[f"{pre}_p"] < SPEC["artefact_p"])
    hits["artefact_flag"] = enr("a_only") & enr("b_only")
    hits["tandem_flag"] = hits.tandem_id >= sl.TANDEM_ID_FLAG
    gcf = dict(zip(zip(mot.pair, mot.family), mot.gc_family))
    hits["gc_family_pair"] = [bool(gcf.get((p, a_), False) and gcf.get((p, b_), False))
                              for p, a_, b_ in zip(hits.pair, hits.family_a, hits.family_b)]
    hits["status"] = np.select(
        [hits.artefact_flag, hits.tandem_flag, ~hits.calibrated, hits.emp_fdr > SPEC["emp_fdr_max"]],
        ["flagged_artefact", "candidate_satellite_like", "undercalibrated", "not_passing_decoy_fdr"], "candidate")
    hits = hits.drop(columns=["_i", "rank"]).merge(pairs[["pair", "group", "triple", "triple_strong"]], on="pair", how="left")
    hits.sort_values(["status", "p"]).to_csv(out / "hits.tsv", sep="\t", index=False)
    tests[tests.q_pair < SPEC["fdr"]].to_csv(out / "tests_q005.tsv.gz", sep="\t", index=False)

    # pair-level table and candidate vs control comparison
    cand_hits = hits[hits.status == "candidate"]
    pt = pairs.copy()
    pt = pt.merge(infos.groupby("pair").agg(windows_scanned=("windows_scanned", "first"),
                                            dropped_periodic=("dropped_periodic", "first")).reset_index(), on="pair", how="left")
    pt["n_tests"] = pt.pair.map(m_pair).fillna(0).astype(int)
    pt["n_hits_any_status"] = pt.pair.map(hits.groupby("pair").size()).fillna(0).astype(int)
    pt["n_candidate_arrangements"] = pt.pair.map(cand_hits.groupby("pair").size()).fillna(0).astype(int)
    best = cand_hits.sort_values("p").drop_duplicates("pair").set_index("pair")
    pt["best_arrangement"] = pt.pair.map(lambda p: f"{best.at[p, 'family_a']}+{best.at[p, 'family_b']}:"
                                         f"{best.at[p, 'orientation']}:{int(best.at[p, 'gap'])}" if p in best.index else "")
    pt["best_fold"] = pt.pair.map(best.fold)
    pt["best_emp_fdr"] = pt.pair.map(best.emp_fdr)
    pt.to_csv(out / "pairs_summary.tsv", sep="\t", index=False)
    comp = []
    for lab, sub in (("candidates", pt[pt.group == "candidate"]), ("triple_39", pt[pt.triple]),
                     ("triple_strong_15", pt[pt.triple_strong])):
        ctl = pt[pt.group == "control"]
        x1, n1 = int((sub.n_candidate_arrangements > 0).sum()), len(sub)
        x0, n0 = int((ctl.n_candidate_arrangements > 0).sum()), len(ctl)
        orr, pf = fisher_exact([[x1, n1 - x1], [x0, n0 - x0]]) if n1 and n0 else (np.nan, np.nan)
        pm = mannwhitneyu(sub.n_candidate_arrangements, ctl.n_candidate_arrangements).pvalue if n1 and n0 else np.nan
        comp.append(dict(set=lab, pairs=n1, with_hit=x1, share=round(x1 / n1, 4) if n1 else np.nan,
                         control_pairs=n0, control_with_hit=x0, control_share=round(x0 / n0, 4) if n0 else np.nan,
                         fisher_or=orr, fisher_p=pf, mannwhitney_p=pm))
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "candidate_vs_control.tsv", sep="\t", index=False)
    print(comp.to_string(index=False))
    summ = dict(tasks=len(infos), pairs=len(pairs), callable_tests=int(m_pair.sum()), tests_q005=int((tests.q_pair < SPEC["fdr"]).sum()),
                pass_shape=len(passing), peaks=len(hits), **hits.status.value_counts().to_dict())
    pd.Series(summ).to_csv(out / "summary_counts.tsv", sep="\t", header=False)
    print(pd.Series(summ).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    for k in ("run-dir", "motifs", "candidates", "all-pairs", "triple", "peaks-dir", "genome", "repeats", "homer", "meme"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--peak-pattern", default="TF.{tf}_peaks.q005.narrowPeak")
    p.add_argument("--cpus", type=int, default=1)
    p.add_argument("--scope", choices=["structural", "all"], default="structural",
                   help="structural: v2 pairs with AF3 5-seed or Boltz strong/weak support (default); all: the 1,198")
    p.add_argument("--extra-pairs", help="comma-separated positive-control pairs, run but kept out of comparisons")
    for name in ("scan", "status", "merge"):
        q = sub.add_parser(name)
        q.add_argument("--run-dir", required=True)
        q.add_argument("--cpus", type=int)
        if name == "scan":
            q.add_argument("--task-id", type=int)
            q.add_argument("--force", action="store_true")
        if name == "merge":
            q.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "scan": cmd_scan, "status": cmd_status, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
