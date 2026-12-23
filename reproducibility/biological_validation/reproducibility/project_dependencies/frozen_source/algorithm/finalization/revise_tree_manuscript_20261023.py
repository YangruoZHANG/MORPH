"""Targeted manuscript revisions with explicit preservation checks."""
from pathlib import Path
import json, hashlib, re

ROOT=Path(__file__).resolve().parents[2]
SRC=Path('C:/Users/22741/.codex/attachments/693c6422-20a9-4344-acb1-ef363bbceecc/已粘贴的文本.txt')
OUT=ROOT/'outputs/Publication_alignment_20261023/manuscript'
OUT.mkdir(parents=True,exist_ok=True)
original=SRC.read_text(encoding='utf-8'); text=original
snippets=(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/METHODS_RESULTS_ALIGNMENT_REPLACEMENTS.tex').read_text(encoding='utf-8')
changes=[]

def replace(old,new,why):
    global text
    assert text.count(old)==1,(why,text.count(old))
    text=text.replace(old,new);changes.append(why)

def span(start,end,new,why):
    global text
    a=text.index(start);b=text.index(end,a)
    text=text[:a]+new+'\n\n'+text[b:];changes.append(why)

def snippet(n):
    s=snippets.index('% '+str(n)+'. ')
    s=snippets.index('\n',s)
    # Skip continued comment lines immediately below the numbered heading.
    lines=snippets[s:].strip().splitlines()
    while lines and lines[0].startswith('%'):lines.pop(0)
    value='\n'.join(lines)
    if '\n% ' in value:value=value.split('\n% ',1)[0]
    return value.strip()

# Methods: preserve upstream root discovery/scoring and mathematical evaluation definitions.
replace('To propagate fixed root anchors through the candidate graph, we assigned\neach candidate edge the weight',
        'The upstream assignment run propagated the fixed root anchors on its\nlocal candidate graph. For completeness, its edge weights were',
        'Separate upstream root propagation from the expanded construction graph')
replace('U_{mr}=H_{mr}C_{mr}.',r'U_{mr}=H_{mr}C_{mr}M_{mr}^{(\mathrm{type})}.',
        'Document the implemented broad-compartment compatibility mask')
replace('Anchor assignments were then restored; rows without support remained zero.',
        'Anchor assignments were then restored; rows without support remained zero.\n'
        +r'Here $M_{mr}^{(\mathrm{type})}\in\{0,1\}$ masked incompatible construction-time broad compartments and root process scopes. '
        'The breast reconstruction loaded the resolved anchors, these continuous\n'
        'memberships, and active assignments from the locked upstream run; it did\n'
        'not refit them on the subsequently expanded multiresolution edge pool.\n'
        'Published cell-type annotations were used only for interpretation and a\n'
        'separately reported sensitivity analysis.',
        'Specify inherited memberships and the role of post hoc annotations')
span('We converted the preliminary order into a state scaffold',
     'This two-level procedure separates coarse branch organization',
     r'''We converted the preliminary order into a preferred state scaffold. The
anchor defined the root state; non-root metacells with preliminary progression
at most \(0.30\) formed an early trunk. Remaining cells were ordered within
each branch and divided into at most three consecutive states, with a target
minimum of four metacells per state. Connected regions of a state were
handled separately during fine-edge selection.

'''+snippet(2)+r'''

Logical state labels were retained for functional summaries. For an exact
topological abstraction, each connected region bearing one logical state
was contracted directly from the selected fine tree. This yielded 44
connected regions and 41 inter-region edges across the three breast trees,
while functional summaries retained 21 logical states. A scaffold exported
separately from candidate edges was not used as an exact fine-tree contraction.''',
     'Describe state-preferred construction, three legal fallback edges, and exact connected-state contraction')
replace(r'''\(C_{\rm func}\) is functional continuity: higher values indicate smoother
within-group program change along pseudotime. Separation, purity, and
continuity measure different properties and are therefore interpreted
jointly rather than collapsed into one score.''',snippet(8),
        'Interpret the implemented squared-rank-correlation statistic accurately')
replace('open circles mark branch--program pairs satisfying the prespecified\nspecialization criteria, and the adjacent circle size records the number of\nbranches in which each program qualified.',
        'dots mark branch--program pairs with spatial-block permutation\n'+r'$q\le0.10$; the complete effect-size table separately records the prespecified specialization gate.',
        'Align the heatmap symbol legend with the regenerated Fig4B')
replace('Panel D maps representative ordered states back to the original tissue\ncoordinates, with state-specific program scores and spatial-support contours.',
        'Panel D maps four selected branch niches to the original tissue\ncoordinates. Background cells use the verified published identities, and\nlabels S1, S2 and subsequent states locate median tissue positions of the\noriginal ordered-state memberships. State medians summarize spatial support;\nthey are not independently fitted developmental nodes.',
        'Align the spatial niche description with verified cell identities')
marker=r'\paragraph{Post hoc visualization of the frozen biological structure.}'
replace(marker,snippet(6)+'\n\n'+r'''\paragraph{Trajectory displays and contextual method comparison.}
Expression-space plots used expression-only PCA--UMAP (30 components,
15 neighbors, minimum distance 0.15, random seed 42). Neither root identity
nor structural pseudotime entered this embedding. Raw-cell display points
inherited their metacell coordinates with fixed small jitter. Tissue views
used original cell and metacell positions. Displayed trajectories were
connected subsets of the selected fine trees, retaining a route from each
fixed anchor to the selected branch endpoints. Black arrows indicated
increasing structural pseudotime; ties used rooted-tree order. The three
connectivity-only links were dashed and were not assigned developmental
arrows.

For the contextual comparison in Fig.~\ref{fig:overview}D, we used the
existing CellRank, PAGA+DPT and Palantir outputs on the same fixed sample of
1,800 cells from the construction-time lymphoid compartment (sample seed
20261021, 313 measured genes, 30 principal components and 30 neighbors).
No RNA-velocity measurements were available. The CellRank initial-state
selection supplied the starting cell for the PAGA+DPT and Palantir runs;
thus these are not three independent root-discovery tests. Paths to the
method-specific endpoints were obtained from native transitions or the
expression-neighbor graph and projected into tissue coordinates. The same
published annotation colors were applied after inference. These raw-cell
views provide spatial context but were not treated as a matched-granularity
benchmark or as experimental validation of lineage accuracy.

'''+marker,'Add verified-cell identity, tumor-neighborhood and display methods without altering root discovery')

# Results, starting at the user's authorized subsection.
span(r'\subsection*{Reconstructing distinct root-conditioned trajectories in breast tissue}',
     r'\begin{figure}[!tbp]',r'''\subsection*{Reconstructing distinct root-conditioned trajectories in breast tissue}
\label{sec:results_reconstruction}

NicheForest reconstructed three rooted progression structures within the
same Xenium breast section, retaining separate branch organization where
root support overlapped. The 64 formal clusters were unchanged and
provided a reference for tissue distribution and expression-space structure
(Fig.~\ref{fig:overview}A). Construction-time compartment summaries and
published cell identities served different roles: the former constrained
eligibility, whereas the latter described the cells contributing to each
trajectory after its topology had been fixed.

The forest contained 883 unique metacells and 974 fine edges, with seven
branches across R0:C13, R1:C00 and R2:C21. The exact anchors were MC1011,
MC0241 and MC2015, respectively. All tissue and expression-space displays
used these same nodes and graph objects (Fig.~\ref{fig:overview}B).
An isolated reconstruction reproduced the node, fine-edge and membership
tables exactly. This separates changes in display coordinates from changes
in the inferred result.

The tissue views placed each root-conditioned structure within a specific
cellular setting (Fig.~\ref{fig:overview}C). The exact R1 anchor contained
77.6\% CD4/CD8 T-cell annotations. R0's anchor contained 53.3\% CD4/CD8 T
cells, while R2's anchor contained both T cells (34.3\%) and macrophages
(30.4\%). R0 therefore did not define an epithelial cancer-cell origin;
its branches instead sampled immune states and their stromal or tumor
interfaces. Along R0-b1, the naive/memory-associated score decreased
with structural pseudotime (Spearman \(\rho=-0.275\), \(q=0.0137\))
within persistently tumor-rich neighborhoods. R0-b0 was more
stromal-associated and showed a decreasing G2/M-associated score
(\(\rho=-0.394\), \(q=0.0349\)). The distinction was thus between
branch-specific programs and cellular contexts, rather than a forced
epithelial-to-immune developmental sequence.

The CellRank, PAGA+DPT and Palantir tissue projections supplied a
complementary view of progression from an existing lymphoid-cell analysis
(Fig.~\ref{fig:overview}D). They illustrated how expression-derived paths
traversed the section, whereas NicheForest retained separate
root-conditioned structures with explicit spatial eligibility and branch
states. We assessed the contribution of those structural constraints in
the supplied-root benchmark below; the tissue projections alone were
not used to rank biological accuracy.''','Rewrite reconstruction Results around fixed anchors and verified cellular context')
span('Of the 5,405 metacells, 4,763 had nonzero support',
     'We next evaluated whether candidate relationships',snippet(4)+r'''
The primary-root map showed the largest membership, whereas the support and
entropy views retained competing-root information
(Fig.~\ref{fig:trajectory_relation}B). Structural sharing was decided by a
separate gate, so continuous compatibility with several roots did not
automatically duplicate a metacell across trees.''','Correct soft-support counts from 4763 to 885 and distinguish sharing definitions')
span('Controlled\ncorruption of the breast forest further tested',
     'For the Xenium breast reconstruction,',snippet(9),
     'Correct the interpretation of the breast edit-operator stress test')
replace('synthetic and corruption tests establish that the refinement mechanism can\nperform candidate-legal changes when warranted.',
        'synthetic tests establish that the refinement operator can execute\ncandidate-legal changes; the breast stress tests assess its specificity\nseparately from the unedited primary result.',
        'Avoid presenting operator execution as validated biological correction')
replace('trajectory-aware UMAP','expression-only UMAP','Update Fig1 embedding legend')
replace('exploratory marker-program annotation and the representative trajectory drawn\nin black.',
        'the original study\'s supervised cell-type annotations and the representative\ntrajectory drawn in black.',
        'Replace exploratory signal classes with verified cell identities in Fig1 caption')
replace(r'\textbf{D}, Corresponding root-specific trajectories in expression-space UMAP.',
        r'''\textbf{D}, CellRank, PAGA+DPT and Palantir trajectories projected into the
original tissue coordinates from an existing 1,800-cell lymphoid subset.
These contextual displays are not a matched-granularity superiority test.''',
        'Replace Fig1D UMAP caption with the three real spatial baselines')
replace('infer its edges or direction.',
        'infer its edges or direction. Orange dashed links mark connectivity-only\nattachments without developmental arrows. The original-study labels identify\ncell populations, not experimentally established ancestors and descendants.',
        'Disclose connector-only links and the role of cell annotations')

span(r'\subsection*{Resolving spatially localized and functionally distinct branch programs}',
     r'\begin{figure}[htbp]',r'''\subsection*{Resolving spatially localized and functionally distinct branch programs}
\label{sec:results_biology}

Root conditioning linked branch structure to distinct biological programs
within the breast tumor microenvironment. The 883 supported metacells
formed three rooted trees, seven branches and 21 logical states
(Fig.~\ref{fig:biology}A). Across 43 prespecified primary gene-panel
scores, every branch had at least one qualifying specialization and one
qualifying ordered program change (Fig.~\ref{fig:biology}B). Seventy of
73 qualifying effects retained their direction and at least half their
original magnitude after exclusion of the 50 branch-construction genes.
The functional differences therefore extended beyond the genes used
directly to partition branches.

The published annotations made the cellular sources of these programs
explicit. R1-b0 was T-cell-enriched, whereas R1-b1 included substantial
stromal representation and R1-b2 occupied a tumor-adjacent context with
proliferative program enrichment. These branches separated T-cell-rich,
stromal-associated and tumor-interface states within one root-conditioned
structure. In R2-b0, T-cell-core score increased along structural
pseudotime (\(\rho=0.421\), \(q=0.0533\)); the branch remained
T-cell-rich across its early, middle and late bins. R2-b1 instead showed
changing myeloid and stromal composition, including an increase in the
macrophage fraction from 11.9\% to 40.7\%. The branch-specific rise of a
B-cell-associated score did not establish T-to-B differentiation: gene
programs were interpreted together with the identities and transcript
contributions of the cells actually present.

Tumor neighborhoods further distinguished the rooted structures. Mean
tumor-cell fractions within 100~\(\mu\mathrm m\) of their metacell centers
were 43.8\%, 24.0\% and 15.9\% for R0, R1 and R2. R0-b1 remained
tumor-rich across the three progression bins (64.2\%, 57.7\% and 65.2\%),
while R0-b0 occupied less tumor-rich, increasingly stromal-associated
neighborhoods. Within R0, tumor-neighborhood fraction was negatively
associated with the IL-2/STAT5-associated panel score after adjustment for
composition, pseudotime and spatial context (partial rank
\(\rho=-0.255\), BH \(q=0.0215\)). The direction persisted across
50--200~\(\mu\mathrm m\) and the invasive-tumor-only definition. This
localized tumor-associated immune-program variation in the existing
section, without equating spatial association with a cancer-induced
cell lineage.

A complexity-matched global tree tested whether the root-conditioned
partition preserved functional distinctions beyond a single-tree
representation. On the same 883 metacells and 43 program scores,
NicheForest increased program separation by \(+0.0570\) (95\% CI
\([+0.0271,+0.0986]\)) and program purity by \(+0.1540\) (95\% CI
\([+0.0921,+0.1880]\)). The squared program--pseudotime association
statistic changed by \(-0.0632\) (95\% CI
\([-0.0863,-0.0116]\)). These measures address different properties:
the observed advantage was clearer separation of branch programs, rather
than a uniform increase in monotonic ordering for every measured program.

The biological map displayed these differences on shared coordinates
(Fig.~\ref{fig:biology}C). Branch identities, structural order and dominant
program modules could be compared directly with the matched global tree,
without changing the embedding between panels. The tissue niche panels
then connected ordered-state locations to the published cell identities
(Fig.~\ref{fig:biology}D), and the Circos display summarized shared and
branch-associated GO/Reactome modules as secondary evidence
(Fig.~\ref{fig:biology}E). Together, these views described how distinct
immune and stromal contexts were organized around the tumor, rather than
assigning a developmental lineage from a pathway name alone.''',
     'Integrate cell identity, branch programs and tumor neighborhoods into the biological Results')
replace('and magnitude criteria.',
        'criteria; the accompanying source table reports effect sizes and the\nfull specialization gate.',
        'Clarify Figure4 heatmap statistics') if text.count('and magnitude criteria.')==1 else None
replace(r'''\textbf{D}, Spatial localization of four selected ordered step niches in the
tissue section.''',r'''\textbf{D}, Four branch niches in tissue coordinates, with cells colored by
verified published identities and labels locating the median spatial support
of the original ordered states.''','Align Figure4D caption with the new identity-based tissue views')

# Deliver complete source and copyable authorized subsections.
replace(r'\end{thebibliography}',r'''\bibitem{janesick2023xenium}
Janesick A, Shelansky R, Gottscho AD, et al.
\newblock High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis.
\newblock Nature Communications. 2023;14:8353.
\newblock doi:10.1038/s41467-023-43458-x.
\end{thebibliography}''','Add the source citation for the original-study cell annotations')
assert text[:text.index(r'\subsection*{Propagating root support')]==original[:original.index(r'\subsection*{Propagating root support')]
def between(s,a,b):return s[s.index(a):s.index(b,s.index(a))]
assert between(text,r'\subsection*{Evaluation framework',r'\subsection*{Functional validation')==between(original,r'\subsection*{Evaluation framework',r'\subsection*{Functional validation')
results_start=r'\subsection*{Reconstructing distinct root-conditioned trajectories in breast tissue}'
outfiles={'Manuscript_tree_revised.tex':text,
          'Results_tree_revised.tex':between(text,results_start,r'\section*{Discussion}'),
          'Methods_tree_revised.tex':between(text,r'\subsection*{Propagating root support',r'\section*{Results}')}
for name,value in outfiles.items():(OUT/name).write_text(value,encoding='utf-8')
(OUT/'CHANGES.md').write_text('# 本轮修改\n\n'+'\n'.join(f'{i+1}. {why}' for i,why in enumerate(changes))+'\n\n保留：Introduction、AMCP 找根与打分、量化指标定义和 Fig3 叙事。\n修订后的文件仍继承原稿未完成的 Discussion 和参考文献占位项；本轮不扩写这些内容。\n',encoding='utf-8')
(OUT/'PRESERVATION_AUDIT.json').write_text(json.dumps({'AMCP_and_earlier_text_identical':True,'evaluation_framework_identical':True,'source_sha256':hashlib.sha256(original.encode()).hexdigest(),'changes':len(changes)},indent=2))
print('Wrote revised manuscript:',OUT,flush=True)

if __name__=='__main__':pass
