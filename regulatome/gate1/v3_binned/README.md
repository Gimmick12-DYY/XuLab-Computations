
## Label mapping (2026-10-30)
The pool called "prc2adj" / "PRC2-adjacent" in the files of this folder is renamed, in all outputs from now on, to
"broad-domain module (WIZ/ZNF644 group)": DR1, THAP6, CHAMP1, WIZ, ZNF644, SRCAP (core; result holds without EZH2/MTF2),
listed with EZH2 and MTF2 in the 8-member version. Old files keep the old unit names (prc2adj*, randadj8_*, randadj6_*):
  prc2adj                  -> broad-domain module (WIZ/ZNF644 group), 8 members incl. EZH2, MTF2
  prc2adj_noEZH2MTF2       -> broad-domain module (WIZ/ZNF644 group), core 6 members
  prc2adj_no<TF>           -> broad-domain module, leave-one-out minus <TF>
  randadj8_NN / randadj6_NN -> matched random pools for the 8- and 6-member versions
PRC2 gene-level edges and the EZH2-MTF2 complex edge are not relabelled (PRC2 representation decision pending).
Relabelled copy of the pooling control: prc2adj_pooling_control_relabelled.tsv
