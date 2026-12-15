# m85 amendment 2: ZNF282 (GSM2466516) and ZNF79 (GSM2466669) peak files are in hg19. ZNF282 peaks called again from our hg38 reads, ZNF79 left out; steps chip and agreement rerun into out/hg38_fix.
import sys, os, subprocess
R = "/work/users/d/y/dyy12/XuLab/regulatome"; W = f"{R}/m85_weak_signal"; N = f"{W}/out/hg38_fix"; os.makedirs(N, exist_ok=True); PK = f"{N}/ZNF282_hg38_peaks.narrowPeak"; B = [f"/work/users/d/y/dyy12/XuLab/data/chip_reps/ZNF282_SRR51970{k}.markdup.bam" for k in (98, 99)]
if not os.path.exists(PK):
    for k, b in enumerate(B): subprocess.run(f"samtools view -b -F 3972 -q 10 {b} > {N}/z{k}.bam", shell=True, check=True)
    subprocess.run(f"env -u PYTHONPATH PATH=/work/users/d/y/dyy12/conda/envs/atac/bin:$PATH macs2 callpeak -t {N}/z0.bam {N}/z1.bam -f BAM -g hs -q 0.01 --nomodel --extsize 100 -n ZNF282_hg38 --outdir {N}", shell=True, check=True); [os.remove(f"{N}/z{k}.bam") for k in (0, 1)]
import re
def fix(s):
    s, a = re.subn(r'f"\{GE\}/ZNF282/GSM2466516[^"]*", "bed"', f'"{PK}", "narrow"', s); s, b = re.subn(r',\s*"ZNF79": \(\[[^\]]*\], "HEK293T"\)', "", s); s, c = re.subn(r'O = f"\{R\}/m85_weak_signal/out"', f'O = "{N}"', s); assert (a, b, c) == (1, 1, 1), (a, b, c); return s
SRC = fix(open(f"{W}/m85_abc.py").read())
if sys.argv[1] == "chip": sys.argv = ["x", "chip"]; exec(SRC)
else:
    s = open(f"{W}/m85_agree.py").read(); i = s.index('_t = open('); j = s.index('.read();', i); s = s[:i] + "_t = SRC" + s[j + len(".read()"):]; exec(s)
