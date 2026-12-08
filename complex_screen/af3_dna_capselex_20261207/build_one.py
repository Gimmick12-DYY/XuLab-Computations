# DNA-included AF3 for the two CAP-SELEX reference pairs (2026-12-07). Composite site = Xie et al. 2025 Supp. Table S7 (cap_selex/raw/MOESM9.xlsx,
# gapped k-mer counts per spacing/orientation): the top-count arrangement for each pair, MLX_FOXK1 TAAACA.CACGTG gap 7 (83 reads) and HOXD10_SREBF2
# TTTACG.CACGCC gap 2 (10 reads). Gap and flank bases come from hg38: the composite is searched in both TFs' HEK293T HITAG summit windows
# (pair_motif_composite/profile/pools/<TF>.tsv, rank order, both strands; exact first, then <= 1 mismatch in the 12 fixed bases) and a 24-bp
# duplex centred on the first hit is written so the composite reads on strand C. Constructs: the pair (chains A, B in panel order) and each TF
# alone with the same duplex (control). Proteins reuse the cached MSAs/templates (as af3_dna_included_20261111/build_inputs.py). Seeds 1-5.
# usage: build_one.py CONSTRUCT   (FOXK1_MLX, FOXK1_MLXsite, MLX_FOXK1site, HOXD10_SREBF2, HOXD10_SREBF2site, SREBF2_HOXD10site)
import json, os, re, subprocess, sys
import pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; C = f"{X}/complex_screen"; G = f"{C}/af3_dna_capselex_20261207"; FA = f"{X}/downstream/cache/hg38.fa"
L = [f"{C}/af3_corr060_20261104/msa_out", f"{C}/af3_novel_20261103/msa_out", f"{C}/af3_local/msa_out", f"{C}/af3_dna/msa_out"]
SITES = {"FOXK1_MLX": ("TAAACA", 7, "CACGTG", "Xie 2025 Table S7 MLX_FOXK1 TAAACA.CACGTG gap 7 (83 reads, top of both orientations)"),
         "HOXD10_SREBF2": ("TTTACG", 2, "CACGCC", "Xie 2025 Table S7 HOXD10_SREBF2 TTTACG.CACGCC gap 2 (10 reads, top; weak preference)")}
CONS = {"FOXK1_MLX": ["FOXK1", "MLX"], "FOXK1_MLXsite": ["FOXK1"], "MLX_FOXK1site": ["MLX"],
        "HOXD10_SREBF2": ["HOXD10", "SREBF2"], "HOXD10_SREBF2site": ["HOXD10"], "SREBF2_HOXD10site": ["SREBF2"]}
SITE_OF = {"FOXK1_MLX": "FOXK1_MLX", "FOXK1_MLXsite": "FOXK1_MLX", "MLX_FOXK1site": "FOXK1_MLX",
           "HOXD10_SREBF2": "HOXD10_SREBF2", "HOXD10_SREBF2site": "HOXD10_SREBF2", "SREBF2_HOXD10site": "HOXD10_SREBF2"}
rc = lambda s: s[::-1].translate(str.maketrans("ACGTN", "TGCAN"))
fx = lambda reg: subprocess.run(["samtools", "faidx", FA] + reg, capture_output=True, text=True, check=True).stdout.split(">")[1:]

def find(site):
    k1, gap, k2, src = SITES[site]; fixed = k1 + "N" * gap + k2; Lc = len(fixed)
    wins = []
    for t in site.split("_"):
        W = pd.read_csv(f"{C}/pair_motif_composite/profile/pools/{t}.tsv", sep="\t")
        wins += [(int(r), t, c, int(s), int(e)) for c, s, e, r in zip(W.c, W.s, W.e, W["rank"])]
    wins.sort()
    seqs = []
    for i in range(0, len(wins), 2000):
        seqs += ["".join(x.split("\n")[1:]).upper() for x in fx([f"{c}:{s+1}-{e}" for _, _, c, s, e in wins[i:i+2000]])]
    for mm in (0, 1):
        for (rk, t, c, s, e), sq in zip(wins, seqs):
            for strand, q in (("+", sq), ("-", rc(sq))):
                for i in range(len(q) - Lc + 1):
                    w = q[i:i+Lc]; n = sum(1 for a, b in zip(w, fixed) if b != "N" and a != b)
                    if n <= mm:
                        p = i if strand == "+" else len(sq) - i - Lc       # start on + strand
                        a = s + p + Lc // 2 - 12
                        d = "".join(fx([f"{c}:{a+1}-{a+24}"])[0].split("\n")[1:]).upper()
                        if strand == "-": d = rc(d)
                        return dict(source=src, mismatches=n, summit_tf=t, summit_rank=rk, window=f"{c}:{s}-{e}", site=f"{c}:{s+p}-{s+p+Lc} ({strand})",
                                    composite=w, dna=d)
    return None

def msa(g):
    for d in L:
        f = f"{d}/{g.lower()}/{g.lower()}_data.json"
        if os.path.exists(f): return f
    raise SystemExit("no MSA " + g)

name = sys.argv[1]; site = SITE_OF[name]; os.makedirs(f"{G}/run_in", exist_ok=True); os.makedirs(f"{G}/sites", exist_ok=True)
sf = f"{G}/sites/{site}.json"
if not os.path.exists(sf):
    r = find(site)
    if r is None:
        k1, gap, k2, src = SITES[site]
        r = dict(source=src + "; NO genomic site found: gap filled with T (assumed bases)", mismatches=None, composite=k1 + "T" * gap + k2)
        r["dna"] = ("ACGT" * 6)[:(24 - len(r["composite"])) // 2] + r["composite"]; r["dna"] += ("ACGT" * 6)[:24 - len(r["dna"])]
    json.dump(r, open(sf + ".tmp", "w")); os.replace(sf + ".tmp", sf)
r = json.load(open(sf)); ch = []
for cid, g in zip("AB", CONS[name]):
    q = json.load(open(msa(g)))["sequences"][0]["protein"]; q["id"] = cid; ch.append({"protein": q})
n = len(ch); ids = "CD" if n == 2 else "BC"
ch += [{"dna": {"id": ids[0], "sequence": r["dna"]}}, {"dna": {"id": ids[1], "sequence": rc(r["dna"])}}]
json.dump({"name": f"{name}_dna", "modelSeeds": [1, 2, 3, 4, 5], "dialect": "alphafold3", "version": 1, "sequences": ch}, open(f"{G}/run_in/{name}.json", "w"))
print(name, json.dumps({k: v for k, v in r.items()}))
