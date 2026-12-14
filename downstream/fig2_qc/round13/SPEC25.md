# Round 25 (user 2026-12-14): sites from our imputed data only, then does bulk ChIP fit
B (priority, r25_imputed_genome.py): all 1 kb bins in the Mdrop5 mask, blacklist removed, no ChIP and no peak calls. Imputed fraction of
cells, each TF scaled to mean 1; score = log2((TF+0.05)/(mean other 5+0.05)); bin goes to its top TF; top 500 (main) / 1,000 per TF.
Main readout is BULK CHIP: centre (whole bin, +-500 bp) minus flank (1-2 kb) log2 ChIP/input per block; own-first = 1,000 site
bootstraps; diagonal p with/without CTCF, also with each ChIP z-scored over blocks. Second readout: % bins with each ChIP's original
peak, fold over mask bins of equal 79-TF imputed signal (50 quantiles). Our raw and imputed own-first are circular here (selection).
A (r25b_r11_raw_vs_imputed.py): round 11 ChIP DESeq2 rows (tornado_chipdeseq2.npz, top 1,000 by LFC), our raw vs imputed, score as r24e
(centre +-100 bp); per TF own block minus mean of other 5, p = 1,000 shuffles of the site labels.
Round 24g (r24g_lowhits.py, r24g_sim.R): counts behind the 103 CTCF raw DESeq2 hits, looser cutoffs, pooled binomial, Poisson simulation.
B2 (2026-12-14, after seeing B): B's top bins hold only 2-6 imputed cells with hundreds of tied scores (r25c_tie_check.py), broken in
genome order. B2 = `r25_imputed_genome.py signal`: bin must also be in the top 5% of that TF's own imputed signal, ties random. One version only.
