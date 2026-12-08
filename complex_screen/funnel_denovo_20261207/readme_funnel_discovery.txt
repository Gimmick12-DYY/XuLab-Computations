3,081 TF pairs (79 HEK293T single-cell TF tracks)
-> 1,198 candidates: top correlation percentile >= 0.75 over the five element-set matrices, known pairs removed (candidates_frozen_v2)
-> shared de novo word (DISCOVERY ONLY, no held-out check): Tomtom q <= 0.05 between a HOMER de novo word of each TF; both words in a family found in <= 10 of 79 TFs and not a Codebook artifact
   79 pairs untestable (a TF has no de novo run: MSX2, NR1D2, RELA, SETDB1, SOX12, ZNF503, ZNF581, ZNF606, ZNF79); 299 pass
-> AF3 5-seed: strong = >= 3/5 seeds ipSAE >= .3 and ipTM >= .4; weak = max ipSAE >= .1
-> 1 triple strong (DDIT3-TBX3), 16 strong or weak
Held-out-validated rule (main): 1 motif pass (DDIT3-XPA, AF3 not run), 0 triples. Database-motif funnel (old): 671 pass, 15 strong, 39 strong or weak.
