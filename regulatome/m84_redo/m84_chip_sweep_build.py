# m84 (SPEC.md, "Added: ChIP-seq cutoff sweep"), step 1: every pair of a ChIP-seq peak region and a gene within 100 kb, 19 TFs, with peak strength, distance and strength x mark x contact. No knockdown data here.
import sys; sys.argv = ["x", "raw"]; s_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1])
RP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]
def one(t):
    fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); act = np.sqrt(a * rpm("me3" if t in RP else "ac", E["c"], E["s"], E["e"])); e = E["el"][k]
    return t, dict(a=a, g=E["g"][k].astype(np.int32), e=e.astype(np.int32), d=E["d"][k].astype(np.int32), w=act[e] * E["C"][k], keep=E["keep"][k])
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 19)) as p: RS = dict(p.imap_unordered(one, CT, chunksize=1))
    S0 = np.load(f"{OB}/lists_link_strength_six_raw.npz", allow_pickle=True)
    for t, o in RS.items():
        i = TFS.index(t); s = np.bincount(o["g"], o["w"], nG); k = o["keep"] & (o["w"] > 0) & (o["w"] >= .02 * s[o["g"]]); L = np.zeros(nG, bool); L[o["g"][k]] = True; assert ((L & OK[i]) == S0[f"chip|{'me3' if t in RP else 'ac'}|hard 100 kb, share 0.02"][i]).all(), t
    np.savez_compressed(f"{OB}/chip_sweep_pairs.npz", tfs=np.array(CT), genes=np.array(UG).astype(str), chrom=np.asarray(CH).astype(str), **{f"{t}|{k}": v for t, o in RS.items() for k, v in o.items()}); print("baseline lists of", len(RS), "TFs equal the saved ones", {t: len(o["a"]) for t, o in RS.items()}); print("done")
