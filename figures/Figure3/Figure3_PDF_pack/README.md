# Figure 3 – editable PDF pack (rebuilt 2026-12-11)

Every Figure 3 plot as a single-page PDF for Adobe Illustrator. Text is live: embedded TrueType Arial (matplotlib `pdf.fonttype = 42`), one text object per string, so words and lines stay whole. Shapes are vector, except the raster parts listed at the end.

All PDFs were regenerated from the committed scripts on Longleaf (no SVG-to-PDF conversion). The exceptions are the hand-made schematic and models, which have no plotting script, and one Hi-C check panel whose script is not in the repo (both marked below).

Every PDF was checked with `figures/Figure3/scripts/check_pdf_text.py`: fonts embedded TrueType, and no line made of one-letter text boxes. Results are in `pdf_text_check.tsv`: 56 ok, 1 with no text (a pure drawing).

Scripts: `paper_figures/figure3/panels/*.py` (run by `make_figure3.py`), `paper_figures/figure3/source_scripts/*.py`, `figures/Figure3/scripts/*.py` (XuLab repo on Longleaf). The export runs are `figures/Figure3/scripts/run_fig3_pdf_export*.sbatch`.

## main/ – current panels

| File | What it is | Source script |
|---|---|---|
| coordinated_binding_schematic.pdf | Schematic of a coordinated binding pair and hub | hand-made SVG, no plotting script (earlier PDF kept, not regenerated; font Liberation Sans, an Arial metric clone) |
| rbbp4_network.pdf | RBBP4 coordinated binding network, every network ≥10 regions (24 in canvas, scale down) | panels/rbbp4_network.py (drawing code in panels/_network.py) |
| rbbp4_hic_circos.pdf | RBBP4 MCC edges with Hi-C loop support, genome circos | panels/rbbp4_hic_circos.py |
| rbbp4_characterization.pdf | RBBP4 pairs and MCC edges on Hi-C loops vs shuffle, plus a pair-class bar | panels/rbbp4_characterization.py |
| rbbp4_chromosomes.pdf | RBBP4 pairs, MCC edges and supporting loops along all chromosomes | panels/rbbp4_chromosomes.py |
| rbbp4_square.pdf | RBBP4 square slot option (pair classes, loop support) | panels/rbbp4_square.py |
| pair_classes.pdf | Pair classes (P–P, P–E, P–R, P–O, E–E, R–R, Rest) for RBBP4, ETS2, all TFs, Hi-C loops; peak ±1 kb, enhancer-first rule | figures/Figure3/scripts/pair_classes.py |
| pair_classes_rbbp4.pdf | The two RBBP4 rows of pair_classes, same style | figures/Figure3/scripts/pair_classes.py (ROWS/STEM option) |
| module_edges_hic_support.pdf | MCC edges in 1 Mb bins, MCCs with loop edges, per-TF shuffle null | panels/module_edges_hic_support.py |
| module_genomic_class.pdf | Genomic class of MCC regions by number of TFs | panels/module_genomic_class.py |
| top_shared_edges_chord.pdf | The 10 most widely shared promoter–enhancer MCC edges (distal end = ENCODE V4 pELS/dELS cCRE) and their TFs | panels/top_shared_edges_chord.py (cCRE table from prepare_source_data.derive_promoter_edges_ccre) |
| go_specific_vs_conserved_summary.pdf | GO terms of TF-specific vs conserved MCC elements | panels/go_specific_vs_conserved_summary.py |
| hic_rbbp4_locus.pdf | Hi-C locus panel, RBBP4 MCC C00057 (FDPS/THBS3); main choice of 2026-11-23 | panels/hic_loci.py |
| hic_ets2_locus.pdf | Hi-C locus panel, ETS2 MCC (ACBD6); alternative | panels/hic_loci.py |
| ets2_network.pdf | ETS2 network overview with a coloured zoom of 12 networks | panels/ets2_network.py |
| ets2_network_genome.pdf | ETS2 whole-genome network, networks ≥30 regions (24 in canvas, scale down) | panels/ets2_network_genome.py |
| se_browser.pdf | Super-enhancer hub browser view | panels/se_browser.py |
| se_3d_structure.pdf | Super-enhancer 3D structure render | panels/se_3d_structure.py |
| se_flower.pdf | Super-enhancer network (flower) | panels/se_flower.py |
| se_shared_legend.pdf | Legend shared by the three SE panels | panels/se_shared_legend.py |

## supplementary/

| File | What it is | Source script |
|---|---|---|
| go_per_tf_great_terms.pdf | GO term × TF matrix (all TFs with terms) | panels/S_go_per_tf_great_terms.py |
| gene_set_dotplot.pdf | Earlier pooled promoter GO comparison (TF-specific vs conserved MCC genes) | panels/S_j_gene_set_dotplot.py |
| S_module_edge_block_null.pdf | MCC edges on loops vs a block-shuffle null, per TF | panels/S_pairs_and_block_null.py |
| S_pairs_loop_support.pdf | Coordinated binding pairs on loops vs shuffle, per TF | panels/S_pairs_and_block_null.py |
| S_rbbp4_permutation.pdf | RBBP4 pairs and MCC edges on loops vs 10,000 shuffles | panels/S_rbbp4_permutation.py |
| S_se_edge_table.pdf | Super-enhancer edge table | panels/S_se_edge_table.py |

## checks/

| File | What it is | Source script |
|---|---|---|
| rbbp4_mcc_apa.pdf | APA of RBBP4 MCC edges vs distance-matched controls (no aggregate dot) | source_scripts/rbbp4_mcc_apa.py |
| hic_rbbp4_locus_C00057.pdf, _C00198, _C00261, _C00355 | First RBBP4 Hi-C locus screen, candidate loci | source_scripts/hic_rbbp4_locus_screen.py |
| hic_rbbp4_locus_candidates_v2.pdf | Wider RBBP4 locus screen, top 5 (10 kb ±10 kb) | source_scripts/hic_rbbp4_locus_screen_v2.py |
| hic_rbbp4_locus_candidates_v3.pdf | RBBP4 locus screen v3 (loop-first, p-MCC), top 5, raw + O/E | source_scripts/hic_rbbp4_locus_screen_v3.py |
| hic_rbbp4_locus_chr6_histone.pdf | RBBP4 chr6 histone-cluster candidate in full locus layout + O/E | source_scripts/hic_rbbp4_chr6_histone_panel.py |
| hic_locus_other_tfs_candidates.pdf | Hi-C locus screen across 16 well-sequenced TFs, top 6 + ETS2 reference | source_scripts/hic_locus_screen_tfs.py |
| go_gene_tf_counts.pdf | Genes by number of TFs (TF-specific vs conserved cut-off) | source_scripts/go_gene_tf_counts.py |
| go_pooled_robustness.pdf | Pooled GO leave-one-TF-out robustness | source_scripts/go_pooled_loo.py |
| g_se_browser_full_triangle.pdf | SE browser with the full Hi-C triangle (check) | no script in the repo; earlier PDF kept, not regenerated |

## old_versions/ – superseded drafts

| File | What it is | Source script |
|---|---|---|
| rbbp4_square_A.pdf | RBBP4 square, two-ring donut draft | rbbp4_square_donut.py (git f5e69b0^, pruned), run with figures/Figure3/scripts/pdf_export_runner.py |
| rbbp4_square_stacked.pdf | First RBBP4 pair-class stacked bars (midpoint rule, 4 rows) | rbbp4_pair_class_stacked.py (git 0e8de10^, renamed to pair_classes.py), via pdf_export_runner.py |
| go_specific_vs_conserved_draft.pdf | Panel j draft | j_go_specific_vs_conserved_draft.py (git f5e69b0^), via pdf_export_runner.py |
| great_draft.pdf | GREAT per-TF draft | j_great_draft.py (git f5e69b0^), via pdf_export_runner.py |
| great_theme_matrix_draft.pdf | GREAT theme matrix draft | j_great_theme_matrix_draft.py (git f5e69b0^), via pdf_export_runner.py |
| handmade_models/*.pdf (7) | Schematic model variants (coordinated pair, hub, rosette, RBBP4, SE hub, icon) | hand-made SVG, no plotting script (earlier PDFs kept; Liberation Sans; hub_model has no text) |
| legacy_pack_names/*.pdf (7) | Earlier pack copies under old names (clique_pairs_by_genomic_class, go_terms, shared_legend_for_3D_structure, super_enhancer_3d_structure / browser / flower, top_shared_clique_edges_chord) | earlier Chrome exports of the then-current panels, kept as they were (text check ok) |

Not exported:
- slot_mockups/rbbp4_square_B and row_option_A/B are layout mock-ups assembled from other panels' SVGs. Their script (rbbp4_square_slot.py) reads panel files under their old names and does not run now.
- checks/d_atac_matched_null and e_hot_region_check (Fig 3 v7, 2026-11-11) were made by scripts pruned with their inputs.
- checks/hic_rbbp4_locus_candidates.png (2026-11-20) was a montage with no script.
- checks/svg_vs_pdf.png is a render comparison, not a plot.

Raster parts (embedded images, everything else vector): module_edges_hic_support – heatmap cells; se_browser and the Hi-C locus panels – Hi-C contact triangles; se_3d_structure – 3D render; the locus-screen contact sheets and the APA – Hi-C matrices.
Large originals (rbbp4_network, ets2_network_genome, rbbp4_hic_circos, top_shared_edges_chord, Hi-C loci) keep their canvas size and must be scaled down when placed.
Figure legend notes: `Figure3/figure_legend_notes.md`.
