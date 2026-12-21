import re,gzip,numpy as np,pandas as pd,sys,os
X="/work/users/d/y/dyy12/XuLab"; s=open(f"{X}/regulatome/m85_weak_signal/m85_abc.py").read(); sys.argv=["x","chip"]; g={}; exec(s[:s.index('if __name__ == "__main__":\n    setup()')],g)
sz={l.split("\t")[0]:int(l.split("\t")[1]) for l in open(f"{X}/downstream/cache/hg38.fa.fai")}
A=pd.read_csv(f"{X}/data/HEK293T_ATAC_union3.bed.gz",sep="\t",header=None)
def ov(D):
    h=0;n=0
    for c,q in D.groupby(0):
        a=A[A[0]==c]
        if not len(a): continue
        n+=len(q); h+=(np.searchsorted(np.sort(a[1].values),q[2].values,"left")>np.searchsorted(np.sort(a[2].values),q[1].values,"right")).sum()
    return 100*h/max(n,1)
L=[(t,[v[1]]) for t,v in g["GA_"].items()]+[(t,v[0]) for t,v in g["GB_"].items()]
for t,fs in L:
    for f in fs:
        D=pd.read_csv(f,sep="\t",header=None,comment="t",usecols=[0,1,2]) if 0 else pd.read_csv(f,sep="\t",header=None); D=D[D[0].astype(str).isin([c for c in sz if "_" not in c])]
        D[[1,2]]=D[[1,2]].astype(int); print(t,os.path.basename(f),len(D),"beyond hg38 end:",int((D[2]>D[0].map(sz)).sum()),"in ATAC %.1f%%"%ov(D),flush=True)
Z="ZNF282"; b=g["GA_"][Z][0]; print(b)
