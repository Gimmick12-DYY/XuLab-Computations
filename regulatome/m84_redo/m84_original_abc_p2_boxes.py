# m84 (SPEC.md, "Added: P2"): box plots of m84_original_abc_boxes.py for version P2.
src_ox = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_boxes.py").read(); exec(src_ox[:src_ox.index("Z5 = np.load(")]); Z6 = np.load(f"{OB}/lists_original_abc_P2.npz", allow_pickle=True); assert (Z6["tfs"].astype(str) == np.array(TF)).all() and (Z6["genes"].astype(str) == GEN).all()
NP = {"ABC + ChIP-seq peaks as sites": ("chipP2|P", "#2E7D5B"), "ABC + our q 0.05 peaks as sites": ("ownP2|P", "#D98C1F"), "ABC + our standard peaks as sites": ("stdP2|P", "#D98C1F")}; N_ = list(NP)
for n, (k, c) in NP.items(): LV[n] = Z6[k] & OK; CO[n] = (c, LG if c == "#2E7D5B" else LO); add("All 19 TFs", I19, n); [add(TF[i], [i], n) for i in I19]
k_ = cvs(N_[0], I19); LEFT, TOP_, BOT_ = .24, .925, .08; fig(N_, "All 19 TFs", sorted(k_, key=lambda t: -k_[t]), "fold_change_boxes_published_ABC_own_peaks_added_chip_and_ours", (16, 12), 10, 0)
exec(src_hx[i1_:].replace("/boxes.tsv", "/boxes_original_abc_P2.tsv"))
