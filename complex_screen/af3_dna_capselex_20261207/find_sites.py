# Finds the CAP-SELEX composite arrangement (Xie 2025 Supp. Table S7, top-count gapped k-mer) in the pair TFs' HITAG summit windows (rank order, both strands).
import re, subprocess, pandas as pd
C = "/work/users/d/y/dyy12/XuLab/complex_screen"; FA = "/work/users/d/y/dyy12/XuLab/downstream/cache/hg38.fa"
rc = lambda s: s[::-1].translate(str.maketrans("ACGTN", "TGCAN"))
for pair, k1, gap, k2 in [("FOXK1_MLX", "TAAACA", 7, "CACGTG"), ("HOXD10_SREBF2", "TTTACG", 2, "CACGCC")]:
    pat = f"(?={k1}[ACGT]{{{gap}}}{k2})"; L = len(k1) + gap + len(k2); hits = []
    for t in pair.split("_"):
        W = pd.read_csv(f"{C}/pair_motif_composite/profile/pools/{t}.tsv", sep="\t").sort_values("rank")
        reg = [f"{c}:{s+1}-{e}" for c, s, e in zip(W.c, W.s, W.e)]; seqs = []
        for i in range(0, len(reg), 2000):
            out = subprocess.run(["samtools", "faidx", FA] + reg[i:i+2000], capture_output=True, text=True, check=True).stdout.split(">")[1:]
            seqs += ["".join(x.split("\n")[1:]).upper() for x in out]
        for (c, s, e, rk), sq in zip(zip(W.c, W.s, W.e, W["rank"]), seqs):
            for m in re.finditer(pat, sq): hits.append((t, int(rk), c, s + m.start(), "+", sq[m.start():m.start()+L]))
            for m in re.finditer(pat, rc(sq)): hits.append((t, int(rk), c, e - m.start() - L, "-", rc(sq)[m.start():m.start()+L]))
        print(pair, t, "windows", len(W))
    print(pair, "hits", len(hits))
    for h in sorted(hits, key=lambda h: h[1])[:8]: print("  ", h)
