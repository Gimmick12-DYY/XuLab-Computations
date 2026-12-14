# m79: network of the 79 panel TFs (spec, 2026-12-14, written before any number)

User (2026-12-14, project chat), with a published network figure: "And this figure will also be something of interest right? This shows the big picture of our regulome". Descriptive draft figure, no test.

Nodes: the 79 panel TFs. HP1 = CBX1 / CBX3 / CBX5 (a link to any of them; values from the one with the strongest linked peak), ZUFSP = ZUP1.
Directed edge A -> B: TF A has a Stage 1 link (lab MACS2 q <= 0.05; summit in the gene's own promoter element or a canonical ABC >= 0.02 element, or within 10 kb of the TSS) to the gene of B. Same rule and element set as Stage 1; the few panel genes outside the 11,228 Perturb-seq genes are added with the same rule. A -> A is not drawn; it is a node attribute ("binds own gene").
Edge attributes: link type (promoter = own promoter element; else ABC distal; else 10 kb), strongest linked peak signal and its rank among all of A's linked genes, largest ABC score, ChromHMM class of the strongest linked peak (m72 definition), frozen v2 candidate pair, Figure 3 coordinated-binding link (m38 rule E).
Evidence mark (external annotation, never used to define or filter an edge): signed z of B after A's knockdown (m23 top 25 %): changed up (z >= 2), changed down (z <= -2), not changed, B not measured, A has no knockdown. In the figure "B not measured" is drawn like "A has no knockdown" (open circle = not tested).
Reference for the mark: share of changed edges beside the share of changed genes among ALL ordered TF pairs with a measured z, linked or not.
Broad TFs: the m45 list of 10.

Counts: edges in total, per link type, per mark; in- and out-degree; the same for the filters: promoter links only; A's top 100 and top 300 linked genes by peak signal (ranked over all its linked genes, then the panel genes among them); non-broad source TFs; and combinations. The figure uses the filter leaving about 150-400 edges; if several do, the one closest to a single plain rule, in this order: top 100, promoter only + top 300, promoter only + non-broad, top 300.
Figure: force-directed layout (networkx, fixed seed), node size = out-degree, circle = TF, triangle = broad TF, one colour (no TF family table in the repo), arrowheads, mid-edge mark: star = B changes after A knockdown, dot = not changed, open circle = not tested; edge colour up #C8553D, down #3B6FB6, else #BDBDBD. Slide and paper, Arial, live text. Draft only; not in the deck.

## Amendment 1 (2026-12-14, before its numbers)
One more column in the edge tables: the changed / not changed mark from the all-cell z of m78 (|z| >= 2), and the share of changed edges beside the share among all measured ordered TF pairs, for the same 63 source TFs and for all usable ones. No figure change.

## Amendment 2 (2026-12-14, before its numbers): TF to gene network
User on the first draft: "where are the genes?". Edge table from the Stage 1 links of all 79 TFs to the 11,228 tested genes, one row per TF-gene pair (strongest linked peak), ranked within the TF by peak signal as in the "top 100" filter. K10 / K25 = each TF's 10 / 25 highest genes. Knockdown call: all-cell benchmark (m82, 77 TFs) is the main one, top 25 % the second. Counts: edges, genes, genes shared by >= 2 / 3 / 5 TFs, share of tested edges that change beside the same TFs' rate over their other tested genes (weighted by the tested edges of each TF); no test. Gene table: TFs linking the gene over all links, in K10, in K25; is it a panel TF. Also the 30 genes linked by the most TFs. No HOT / CpG flag: no such gene annotation is at hand.
Draft figure for K10: TFs #D98C1F sized by linked genes (triangle = broad), genes #9A9A9A sized by the number of TFs linking them, gene names only for >= 3 TFs in the set or a changed edge; edges grey, up #C8553D, down #3B6FB6, not tested dashed light grey.
