"""Core of the TF-pair motif spacing / orientation scan.

Adapted from Yutian's tf-spacing-analysis (scripts/spacing_test.py, run_293T.py, exploratory_scan.py,
scan_hpc.py; received 2026-12-07). The test itself is hers: count regions holding motif A and motif B at a
given orientation and gap (+-1 bp), conditional on both motifs being present, against a null that swaps
the B site lists between regions. Changes are marked FIX-n, n = item in SPEC.md:

  FIX-1  motif calling against the pair's own (local) base composition instead of a fixed AT-rich background;
         the swap null permutes only within GC x CpG strata, so GC/CpG-island clustering is not read as spacing.
  FIX-2  overlapping summit windows are merged per locus (one window per cluster, highest signal kept);
         overlapping hits of one motif (incl. both-strand hits of palindromes) collapse to the best hit;
         for a family paired with itself the two mirror orientations are one test.
  FIX-3  windows overlapping RepeatMasker Simple_repeat / Low_complexity / Satellite, or with strong internal
         periodicity (unannotated tandem arrays), are dropped; hits get a tandem self-arrangement flag.

Conventions (hers): gap = bases between the two cores (0 = adjacent); with A on +:
  AB_same A-> .. B->   convergent A-> .. <-B   BA_same B-> .. A->   divergent <-B .. A->
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

HALF = 100
REGION_LEN = 2 * HALF + 1
GAP_MIN, GAP_MAX = -4, 30
TOL = 1
ORIENTS = ["AB_same", "convergent", "BA_same", "divergent"]
CORE_IC = 0.5
CANON = {f"chr{i}" for i in list(range(1, 23)) + ["X", "Y"]}
REPEAT_CLASSES = {"Simple_repeat", "Low_complexity", "Satellite"}
PERIOD_MAX = 40
PERIOD_ID_DROP = 0.6       # window dropped if identity at some period 2..40 reaches this
TANDEM_ID_FLAG = 0.45      # hit flagged if the median identity at its period, over contributing regions, reaches this


# ------------------------------------------------------------------ motifs
def ic(p):
    return 2 + (p * np.log2(p)).sum(axis=1)


def trim(p):
    v = ic(p)
    keep = np.where(v >= CORE_IC)[0]
    return p if len(keep) == 0 else p[keep[0]: keep[-1] + 1]


def consensus(core):
    return "".join("ACGT"[int(np.argmax(c))] if max(c) >= 0.5 else "N" for c in core)


def _prob(m):
    m = np.clip(np.asarray(m, float), 0, None)
    m = m / m.sum(axis=1, keepdims=True) + 0.001
    return m / m.sum(axis=1, keepdims=True)


def read_homer(path):
    out, cur, mat = {}, None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if cur is not None and mat:
                out.setdefault(cur, _prob(mat))
            cur, mat = line[1:].split("\t")[1], []
        elif cur is not None and line.strip():
            mat.append([float(v) for v in line.split()[:4]])
    if cur is not None and mat:
        out.setdefault(cur, _prob(mat))
    return out


def read_meme(path):
    out, cur, mat = {}, None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("MOTIF"):
            if cur is not None and mat:
                out.setdefault(cur, _prob(mat))
            cur, mat = line.split()[1], []
        elif cur is not None:
            f = line.split()
            if len(f) == 4:
                try:
                    mat.append([float(v) for v in f])
                except ValueError:
                    pass
    if cur is not None and mat:
        out.setdefault(cur, _prob(mat))
    return out


def sim_matrix(A, B, min_overlap=6):
    """HOMER-style similarity (as in build_pair_motif_lookup.py): max over strand/offset of the Pearson r
    between two matrices placed on a common span, uncovered columns padded with 0.25."""
    out = np.full((len(A), len(B)), -1.0)
    ga, gb = {}, {}
    for i, m in enumerate(A):
        ga.setdefault(len(m), []).append(i)
    for j, m in enumerate(B):
        gb.setdefault(len(m), []).append(j)
    for la, ia in ga.items():
        XA = np.stack([A[i] for i in ia])
        for lb, jb in gb.items():
            XB = np.stack([B[j] for j in jb])
            best = np.full((len(ia), len(jb)), -1.0)
            mo = min(min_overlap, la, lb)
            for Y in (XB, XB[:, ::-1, ::-1]):
                for off in range(-(lb - mo), la - mo + 1):
                    s0, s1 = min(0, off), max(la, off + lb)
                    W = s1 - s0
                    PA = np.full((len(ia), W, 4), .25)
                    PA[:, -s0:-s0 + la] = XA
                    PB = np.full((len(jb), W, 4), .25)
                    PB[:, off - s0:off - s0 + lb] = Y
                    a = PA.reshape(len(ia), -1)
                    b = PB.reshape(len(jb), -1)
                    a = a - a.mean(1, keepdims=True)
                    b = b - b.mean(1, keepdims=True)
                    r = (a @ b.T) / (np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :] + 1e-12)
                    best = np.maximum(best, r)
            out[np.ix_(ia, jb)] = best
    return out


# ------------------------------------------------------------------ genome
class Genome:
    """minimal indexed FASTA reader (keeps case: UCSC soft-masking = lower case)"""

    def __init__(self, fa):
        self.fa = str(fa)
        fai = pd.read_csv(self.fa + ".fai", sep="\t", header=None, index_col=0)
        self.idx = {c: tuple(int(x) for x in r[[1, 2, 3, 4]]) for c, r in fai.iterrows()}
        self.fh = open(self.fa, "rb")

    def size(self, c):
        return self.idx[c][0]

    def fetch(self, c, s, e):
        length, off, lb, lw = self.idx[c]
        s, e = max(0, s), min(e, length)
        a = off + (s // lb) * lw + s % lb
        b = off + (e // lb) * lw + e % lb
        self.fh.seek(a)
        return self.fh.read(b - a).decode().replace("\n", "").replace("\r", "")


def mask(seq):
    """FIX (hers): soft-masked repeats (lower case) -> N"""
    return "".join(ch if ch.isupper() else "N" for ch in seq)


# ------------------------------------------------------------------ peaks and windows
def read_peaks(path):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=["chrom", "start", "end", "signal", "summit"])
    d = pd.read_csv(p, sep="\t", header=None, usecols=[0, 1, 2, 6, 9])
    d.columns = ["chrom", "start", "end", "signal", "summit"]
    return d[d.chrom.isin(CANON)].reset_index(drop=True)


def summit_windows(pk, genome):
    s = pk.start + pk.summit
    w = pd.DataFrame({"chrom": pk.chrom, "start": s - HALF, "end": s + HALF + 1, "signal": pk.signal})
    size = w.chrom.map({c: genome.size(c) for c in w.chrom.unique()})
    return w[(w.start >= 0) & (w.end <= size)].reset_index(drop=True)


def merge_windows(w):
    """FIX-2: one window per cluster of overlapping summit windows (the highest-signal summit kept)"""
    if len(w) == 0:
        return w
    w = w.sort_values(["chrom", "start"]).reset_index(drop=True)
    prev_end = w.groupby("chrom").end.cummax().groupby(w.chrom).shift()
    new = prev_end.isna() | (w.start >= prev_end)
    cl = new.cumsum()
    return w.loc[w.groupby(cl).signal.idxmax()].reset_index(drop=True)


def overlaps(w, iv):
    """bool per window: overlaps any interval in iv (chrom, start, end), half-open"""
    out = np.zeros(len(w), bool)
    if len(w) == 0 or len(iv) == 0:
        return out
    for c, gw in w.groupby("chrom"):
        gi = iv[iv.chrom == c]
        if len(gi) == 0:
            continue
        gi = gi.sort_values("start")
        st_, en = gi.start.to_numpy(), np.maximum.accumulate(gi.end.to_numpy())
        k = np.searchsorted(st_, gw.end.to_numpy(), side="left") - 1
        ok = k >= 0
        hit = np.zeros(len(gw), bool)
        hit[ok] = en[k[ok]] > gw.start.to_numpy()[ok]
        out[gw.index.to_numpy()] = hit
    return out


def load_repeats(path):
    """RepeatMasker Simple_repeat / Low_complexity / Satellite intervals; path = UCSC rmsk.txt.gz or a 3-col bed"""
    path = str(path)
    if path.endswith(".bed") or path.endswith(".bed.gz"):
        d = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2])
        d.columns = ["chrom", "start", "end"]
        return d
    d = pd.read_csv(path, sep="\t", header=None, usecols=[5, 6, 7, 11])
    d.columns = ["chrom", "start", "end", "cls"]
    return d[d.cls.isin(REPEAT_CLASSES) & d.chrom.isin(CANON)][["chrom", "start", "end"]].reset_index(drop=True)


def periodic_identity(seq, periods=range(2, PERIOD_MAX + 1), min_pairs=60):
    """identity of seq[i] and seq[i+p] over non-N positions, per period (nan if too few comparable bases)"""
    a = np.frombuffer(seq.encode(), dtype=np.uint8)
    out = {}
    for p in periods:
        x, y = a[:-p], a[p:]
        ok = (x != 78) & (y != 78)
        out[p] = (x[ok] == y[ok]).mean() if ok.sum() >= min_pairs else np.nan
    return out


def max_periodic_identity(seq):
    v = [x for x in periodic_identity(seq).values() if x == x]
    return max(v) if v else 0.0


def gc_cpg(seqs):
    gc, cpg = np.zeros(len(seqs)), np.zeros(len(seqs))
    for i, s in enumerate(seqs):
        n = sum(s.count(b) for b in "ACGT")
        g, c = s.count("G"), s.count("C")
        gc[i] = (g + c) / n if n else 0.5
        cpg[i] = s.count("CG") * n / (g * c) if g and c else 0.0
    return gc, cpg


def strata(seqs):
    """FIX-1: GC quintile x CpG obs/exp tercile within the set (up to 15 strata)"""
    if not seqs:
        return np.zeros(0, int)
    gc, cpg = gc_cpg(seqs)
    q = lambda x, k: np.searchsorted(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]), x, side="right")
    return q(gc, 5) * 3 + q(cpg, 3)


def local_bg(seqs):
    """FIX-1: strand-symmetric base composition of the (masked) sequences"""
    cnt = np.array([sum(s.count(b) for s in seqs) for b in "ACGT"], float) + 1
    at, cg = (cnt[0] + cnt[3]) / 2, (cnt[1] + cnt[2]) / 2
    bg = np.array([at, cg, cg, at])
    return list(bg / bg.sum())


def pair_regions(peaks_a, peaks_b, genome, repeats):
    """co-bound / A-only / B-only windows for one pair. Anchor = TF with fewer peaks (hers).
    Returns dict name -> DataFrame (chrom, start, end, signal) after merging and repeat filtering, plus counts."""
    pa, pb = peaks_a, peaks_b
    if len(pa) == 0 or len(pb) == 0:
        return None, {}
    a_first = len(pa) <= len(pb)
    anc, oth = (pa, pb) if a_first else (pb, pa)
    wa = merge_windows(summit_windows(anc, genome))
    wo = merge_windows(summit_windows(oth, genome))
    sets = {"cobound": wa[overlaps(wa, oth)], "anchor_only": wa[~overlaps(wa, oth)], "other_only": wo[~overlaps(wo, anc)]}
    info = dict(anchor_is_a=a_first, anchor_windows=len(wa), cobound_windows_merged=len(sets["cobound"]))
    out = {}
    for k, w in sets.items():
        w = w.reset_index(drop=True)
        rep = overlaps(w, repeats)
        out[k] = w[~rep].reset_index(drop=True)
        info[f"{k}_repeat_dropped"] = int(rep.sum())
    out["a_only"] = out.pop("anchor_only" if a_first else "other_only")
    out["b_only"] = out.pop("other_only" if a_first else "anchor_only")
    return out, info


def fetch_masked(win, genome, max_masked=0.5):
    """masked sequences; windows more than max_masked N, or with strong periodicity (FIX-3), are dropped.
    Returns (seqs, kept DataFrame, n_dropped_masked, n_dropped_periodic)"""
    seqs, keep, n_m, n_p = [], [], 0, 0
    for i, r in enumerate(win.itertuples()):
        s = mask(genome.fetch(r.chrom, r.start, r.end))
        if s.count("N") > max_masked * len(s):
            n_m += 1
            continue
        if max_periodic_identity(s) >= PERIOD_ID_DROP:
            n_p += 1
            continue
        seqs.append(s)
        keep.append(i)
    return seqs, win.iloc[keep].reset_index(drop=True), n_m, n_p


# ------------------------------------------------------------------ scanning
def _logodds(p, bg):
    return [list(np.log2(p[:, j] / bg[j])) for j in range(4)]


def scan(seqs, pwm, bg, p_thresh):
    """MOODS scan of both strands against background bg (FIX-1). Overlapping hits of this motif in a region
    collapse to the best-scoring one (FIX-2), which also merges both-strand hits of palindromes."""
    import MOODS.scan
    import MOODS.tools
    m = _logodds(np.asarray(pwm, float), bg)
    mats = [m, MOODS.tools.reverse_complement(m)]
    th = [MOODS.tools.threshold_from_p(x, bg, p_thresh) for x in mats]
    sc = MOODS.scan.Scanner(7)
    sc.set_motifs(mats, bg, th)
    reg, pos, plus, score = [], [], [], []
    for i, s in enumerate(seqs):
        res = sc.scan(s)
        for k, strand in ((0, True), (1, False)):
            for h in res[k]:
                reg.append(i)
                pos.append(h.pos)
                plus.append(strand)
                score.append(h.score)
    h = pd.DataFrame({"region": np.array(reg, int), "pos": np.array(pos, int), "plus": np.array(plus, bool),
                      "score": np.array(score, float)})
    return collapse_hits(h, len(pwm))


def collapse_hits(h, L):
    if len(h) == 0:
        return h
    h = h.sort_values(["region", "pos"]).reset_index(drop=True)
    new = (h.region.diff() != 0) | (h.pos.diff() >= L)
    return h.loc[h.groupby(new.cumsum()).score.idxmax()].reset_index(drop=True)


def config(pa, a_plus, la, pb, b_plus, lb):
    a0 = np.where(a_plus, pa, -(pa + la - 1))
    b0 = np.where(a_plus, pb, -(pb + lb - 1))
    bp = np.where(a_plus, b_plus, ~b_plus)
    down = b0 > a0
    gap = np.where(down, b0 - a0 - la, a0 - b0 - lb)
    code = np.where(down, np.where(bp, 0, 1), np.where(bp, 2, 3))
    return gap, code


class SpacingData:
    """regions holding both motifs; presence of each orientation x gap; stratified swap null"""

    def __init__(self, ha, hb, la, lb, set_strata, self_pair=False):
        both = np.intersect1d(ha.region.unique(), hb.region.unique()) if len(ha) and len(hb) else np.array([], int)
        self.regions = both
        self.n = len(both)
        self.la, self.lb, self.self_pair = la, lb, self_pair
        if self.n == 0:
            return
        idx = pd.Series(np.arange(self.n), index=both)
        ha = ha[ha.region.isin(both)].sort_values("region")
        hb = hb[hb.region.isin(both)].sort_values("region")
        self.a_reg = idx[ha.region].to_numpy()
        self.a_pos, self.a_plus = ha.pos.to_numpy(), ha.plus.to_numpy()
        self.b_reg = idx[hb.region].to_numpy()
        self.b_pos, self.b_plus = hb.pos.to_numpy(), hb.plus.to_numpy()
        self.nb = np.bincount(self.b_reg, minlength=self.n)
        self.b_start = np.concatenate([[0], np.cumsum(self.nb)[:-1]])
        self.strata = np.asarray(set_strata)[both]
        self.base = np.lexsort((np.arange(self.n), self.strata))

    def presence(self, donor=None):
        donor = np.arange(self.n) if donor is None else donor
        nb_d = self.nb[donor[self.a_reg]]
        ai = np.repeat(np.arange(len(self.a_reg)), nb_d)
        start = np.repeat(self.b_start[donor[self.a_reg]], nb_d)
        within = np.arange(len(ai)) - np.repeat(np.cumsum(nb_d) - nb_d, nb_d)
        bi = start + within
        gap, code = config(self.a_pos[ai], self.a_plus[ai], self.la, self.b_pos[bi], self.b_plus[bi], self.lb)
        if self.self_pair:  # FIX-2: a family with itself: AB_same and BA_same are the same arrangement
            code = np.where(code == 2, 0, code)
        ok = (gap >= GAP_MIN) & (gap <= GAP_MAX)
        pres = np.zeros((self.n, 4, GAP_MAX - GAP_MIN + 1), bool)
        pres[self.a_reg[ai][ok], code[ok], gap[ok] - GAP_MIN] = True
        return pres

    @staticmethod
    def windowed(pres):
        G = pres.shape[2]
        w = np.zeros(pres.shape[:2] + (G - 2 * TOL,), bool)
        for k in range(2 * TOL + 1):
            w |= pres[:, :, k:G - 2 * TOL + k]
        return w  # [region, orient, centre]; centre j = gap GAP_MIN + TOL + j

    def null_donor(self, rng):
        """FIX-1: swap B site lists only between regions of the same GC x CpG stratum"""
        order = np.lexsort((rng.random(self.n), self.strata))
        donor = np.empty(self.n, int)
        donor[self.base] = order
        return donor

    def scan_all(self, n_perm, seed):
        rng = np.random.default_rng(seed)
        w = self.windowed(self.presence())
        obs = w.sum(axis=0)
        s = np.zeros(obs.shape)
        ge = np.zeros(obs.shape)
        for _ in range(n_perm):
            c = self.windowed(self.presence(self.null_donor(rng))).sum(axis=0)
            s += c
            ge += c >= obs
        return w, obs, s / n_perm, (1 + ge) / (1 + n_perm)

    def test_one(self, orientation, gap, n_perm, seed):
        o = ORIENTS.index(orientation)
        j = gap - GAP_MIN - TOL
        rng = np.random.default_rng(seed)
        obs = self.windowed(self.presence())[:, o, j].sum()
        nul = np.array([self.windowed(self.presence(self.null_donor(rng)))[:, o, j].sum() for _ in range(n_perm)])
        return int(obs), float(nul.mean()), float((1 + (nul >= obs).sum()) / (1 + n_perm))


def decoy(core, seed):
    """B's matrix with its columns shuffled (hers); at least half the columns move"""
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(len(core))
        if (perm != np.arange(len(core))).sum() >= max(1, len(core) // 2):
            return core[perm]
