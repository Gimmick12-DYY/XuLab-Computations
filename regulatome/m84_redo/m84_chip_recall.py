# m84 (SPEC.md, "Added: ENCODE ChIP-seq peaks called again"), step 1: MACS2 on both replicates together against the matched control, one TF per array task. Reads only files that are already here.
import os, sys, subprocess, shutil, pandas as pd
T_ = ["CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777", "SETDB1", "ZNF768"]; t = T_[int(sys.argv[1])]; D = "/work/users/d/y/dyy12/XuLab/data"; OUT = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/chip_recall"; os.makedirs(OUT, exist_ok=True); RP, CI = f"{D}/chip_reps", f"{D}/chip_inputs"; EG = (f"{CI}/ENCFF757KLZ.bam", "46805f3e97508775c87cfbae5ea651b2")
FI = {"CTCF": ([(f"{D}/ENCFF139DCW.bam", "3daf3fb9dc1b850798b65abf3f38daa9"), (f"{RP}/ENCFF474ZKB.bam", "5648e7d36a7d56d008c408dad10701d4")], (f"{CI}/ENCFF064SFP.bam", "28a006fb188ccdd57520bc7df575a483"), 110),
      "MAZ": ([(f"{D}/MAZ_HEK293.bam", "a1355a30f8ffb8f54bc384a55fe164f0"), (f"{RP}/ENCFF298ZTU.bam", "7d75cf87fc70e0432103cf3d92c2abe1")], EG, 0),
      "ZBTB7A": ([(f"{D}/ZBTB7A_HEK293.bam", "f87cff7ea801dae57d6cc058c0d97117"), (f"{RP}/ENCFF421CTJ.bam", "a7adbb6b8c812c8acd22443b90332bd7")], EG, 0),
      "ZIC2": ([(f"{D}/ZIC2_HEK293.bam", "b0b11aed5ea14baa96134725c1877aff"), (f"{RP}/ENCFF042EMQ.bam", "2f82241840e6044fcf8e55b711220d9f")], EG, 0),
      "ZNF777": ([(f"{D}/ZNF777_HEK293.bam", "0b32888977ff20dcb7aa1a6901d5660c"), (f"{RP}/ENCFF859NFR.bam", "35125aa78d30214db0c8fae7d9641950")], EG, 0),
      "SETDB1": ([(f"{D}/SETDB1_HEK293.bam", "b046fd1d2da2210bf69b4e8bb6c90687")], (f"{CI}/ENCFF029VLD.bam", "31fdf89dbd8622f2c5d616a1d2737b69"), 270),
      "ZNF768": ([(f"{RP}/ENCFF921GNM.bam", "c8dcb83ef64dfdd7419f2c7f32ea8e8e"), (f"{RP}/ENCFF589XGU.bam", "491479353a826b04e50e754f7259a50c")], EG, 0)}
tr, ct, ext = FI[t]; N = f"{OUT}/{t}_recalled_peaks.narrowPeak"; assert not os.path.exists(N), "already called"; ps = [(f, m, subprocess.Popen(["md5sum", f], stdout=subprocess.PIPE, text=True)) for f, m in tr + [ct]]
W = f"{OUT}/tmp_{t}"; os.makedirs(W, exist_ok=True); md = ["-f", "BAM", "--nomodel", "--extsize", str(ext)] if ext else ["-f", "BAMPE"]; env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; env.update(PATH="/work/users/d/y/dyy12/conda/envs/atac/bin:" + env["PATH"], TMPDIR=W)
cmd = ["macs2", "callpeak", "-t", *[f for f, _ in tr], "-c", ct[0], *md, "-g", "hs", "-q", "0.01", "-n", t, "--outdir", W, "--tempdir", W, "--buffer-size", "1000000"]; print(" ".join(cmd), flush=True); subprocess.run(cmd, env=env, check=True)
for f, m, p in ps: s = p.communicate()[0].split()[0]; print(f, "md5 equals ENCODE:", s == m); assert s == m, f
P = pd.read_csv(f"{W}/{t}_peaks.narrowPeak", sep="\t", header=None); K = P[(P[7] > 5) & (P[8] > 2)]; print("peaks called", len(P), "with p < 1e-5 and q < 1e-2", len(K)); K.to_csv(N + ".part", sep="\t", header=False, index=False); os.rename(N + ".part", N); shutil.copy(f"{W}/{t}_peaks.xls", f"{OUT}/{t}_macs2.xls"); shutil.rmtree(W); print("done")
