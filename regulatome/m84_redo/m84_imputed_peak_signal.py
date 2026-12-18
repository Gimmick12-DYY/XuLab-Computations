# m84 (SPEC.md, "Added: the same for the imputed data, peak strength as the signal"), step 1: the MACS2 call of m84_imputed_sites.py again, keeping the signal column. usage: TF name or index.
src_s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_sites.py").read()
def take_signal(old, P):  # same intervals; MACS2 may list the sub-peaks of an interval in another order or place a summit elsewhere on a flat top, so pair them by p and q inside the interval
    old, P = old.reset_index(drop=True), P.reset_index(drop=True); k = ["c", "start", "end"]; assert len(old) == len(P) and all((old[x].values == P[x].values).all() for x in k), "intervals differ"
    iv = old.groupby(k, sort=False).ngroup().values; a = np.lexsort((old.summit, old.q, old.p, iv)); b = np.lexsort((P.summit, P.q, P.p, iv)); assert np.allclose(old.p.values[a], P.p.values[b]) and np.allclose(old.q.values[a], P.q.values[b]), "p or q differ"
    g = np.empty(len(old)); g[a] = P.signal.values[b]; mv = np.abs(old.summit.values[a] - P.summit.values[b]); print(f"intervals, p and q as before; listed in another order {(a != b).sum()}, summit placed elsewhere {(mv > 0).sum()}, farthest {mv.max()} bp"); old["signal"] = g; return old
for a_s, b_s in (('/imputed_sites"; os', '/imputed_sites_signal"; os'), ("p=P[7], q=P[8]))", "p=P[7], q=P[8], signal=P[6]))"), ('P.to_csv(f"{O}/{t}.summits.tsv.gz"', 'P = take_signal(pd.read_csv(f"{O[:-7]}/{t}.summits.tsv.gz", sep="\\t"), P); P.to_csv(f"{O}/{t}.summits.tsv.gz"')): assert src_s.count(a_s) == 1, a_s; src_s = src_s.replace(a_s, b_s)
exec(src_s)
