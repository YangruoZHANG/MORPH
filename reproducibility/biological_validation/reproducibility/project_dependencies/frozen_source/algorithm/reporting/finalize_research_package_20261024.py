"""Gather portable sources and coherent manuscript/deck inputs, not old claims."""
from pathlib import Path
import json,shutil,sys,importlib.metadata,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/NicheForest_current_research_freeze_20261024'

def copytree(source,target):
 shutil.copytree(source,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))

def main():
 # Every current constructor, failed alternative and independent confirmation
 # has its source, not merely the winning plots, in the teammate package.
 files=[
 'algorithm/experimental/validate_count_aware_forest_v6_20261023.py',
 'algorithm/experimental/compare_multpath_ordering_v10_20261023.py',
 'algorithm/validation/confirm_multipath_ordering_v10_20261023.py',
 'algorithm/validation/audit_full_chain_sensitivity_v13_20261023.py',
 'algorithm/validation/audit_supported_state_partitions_v12_20261023.py',
 'algorithm/validation/audit_epithelial_stage_stability_20261024.py',
 'algorithm/experimental/realize_tissue_local_routes_v18_20261024.py',
 'algorithm/experimental/soft_order_spatial_realization_v19_20261024.py',
 'algorithm/visualization/draw_research_freeze_20261024.py',
 'algorithm/visualization/draw_research_figures24_20261024.py',
 'algorithm/visualization/compute_real_cell_umap_20261024.py',
 'algorithm/visualization/build_current_research_pptx_20261024.mjs',
 'algorithm/validation/run_secondary_stromal_native_comparison_20261024.py',
 'algorithm/reporting/prepare_research_freeze_20261024.py',
 'algorithm/reporting/finalize_research_package_20261024.py']
 files.append('algorithm/reporting/verify_and_archive_current_research_20261024.py')
 for rel in files:
  source=ROOT/rel
  if source.exists():
   target=OUT/'code'/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(source,target)
 copytree(ROOT/'outputs/Native_regional_comparison_20261024',OUT/'native_inputs')
 copytree(ROOT/'outputs/Current_constructor_original_metrics_20261024',OUT/'evidence/original_metric_confirmation')
 # Include all actual simulated counts and truth from the confirmation cohort.
 a=ROOT/'outputs/Multipath_ordering_v10_confirmation_20261023'
 for folder in a.iterdir():
  if folder.is_dir():copytree(folder,OUT/'evidence/ordering_confirmation'/folder.name)
 shutil.copy2(ROOT/'outputs/End_to_end_method_audit_20261023/literature/VERIFIED_SOURCE_MANIFEST.json',OUT/'evidence/VERIFIED_LITERATURE_MANIFEST.json')
 env={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','anndata','scanpy','cellrank','palantir','umap-learn','matplotlib','networkx','igraph','leidenalg']}
 (OUT/'requirements.txt').write_text('\n'.join(k+'=='+v for k,v in env.items())+'\n')
 (OUT/'evidence/ENVIRONMENT.json').write_text(json.dumps({'python':sys.version,'packages':env},indent=2))
 # Preserve original Figure3 artwork as separately identified historical evidence.
 old=json.loads((ROOT/'outputs/Unified_result_candidate_20261023_v2/_build/all_figures.json').read_text(encoding='utf-8'))
 old3=next(x for x in old if x['figure']==3);assetdir=OUT/'panels/historical_figure3';assetdir.mkdir(exist_ok=True)
 for key,value in old3['assets'].items():
  source=Path(value['path']);target=assetdir/source.name;shutil.copy2(source,target);value['path']=str(target)
 old3['scope']='Historical constructor benchmark artwork retained unchanged; not a current-constructor evaluation.'
 manifests=[]
 for number in [1,2,3,4]:manifests.append(old3 if number==3 else json.loads((OUT/f'_build/figure{number}_manifest.json').read_text()))
 for m in manifests:
  for value in m['assets'].values():value['path']=Path(value['path']).relative_to(OUT).as_posix()
 (OUT/'_build/all_figures.json').write_text(json.dumps(manifests,indent=2))
 # New citations use metadata already verified against the primary article.
 literature=json.loads((OUT/'evidence/VERIFIED_LITERATURE_MANIFEST.json').read_text(encoding='utf-8'))
 keys={'CellRank2':'weiler2024cellrank2','PAGA':'wolf2019paga','Pearson_residuals':'lause2021pearson','TraSig':'li2022trasig','COMMOT':'cang2023commot','Original_breast':'janesick2023xenium'}
 # Match on DOI, not private archive labels.
 doi_keys={'10.1038/s41592-024-02303-9':'weiler2024cellrank2','10.1186/s13059-019-1663-x':'wolf2019paga','10.1186/s13059-021-02451-7':'lause2021pearson','10.1186/s13059-022-02629-7':'li2022trasig','10.1038/s41592-022-01728-4':'cang2023commot','10.1038/s41467-023-43458-x':'janesick2023xenium'}
 bibliography=[]
 for r in literature:
  doi=r.get('doi',r.get('requested_doi'))
  if doi not in doi_keys:continue
  text=f"\\bibitem{{{doi_keys[doi]}}}\n{r['authorString']} {r['title']} {r['journalTitle']}. {r['pubYear']}. doi: {doi}.\n"
  bibliography.append(text.replace('&',r'\&'))
 bib='\n'.join(bibliography);(OUT/'manuscript/Verified_current_references.tex').write_text(bib,encoding='utf-8')
 method=(OUT/'manuscript/Construction_Methods.tex').read_text(encoding='utf-8');results=(OUT/'manuscript/Construction_Results.tex').read_text(encoding='utf-8')
 results=results.replace('\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth,height=.82\\textheight,keepaspectratio]{../Figure4_current.pdf}',
  '% Figure3 artwork is reserved for the teammate revision.\n\\setcounter{figure}{3}\n\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth,height=.82\\textheight,keepaspectratio]{../Figure4_current.pdf}')
 (OUT/'manuscript/Construction_Results.tex').write_text(results,encoding='utf-8')
 standalone=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=22mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,hyperref}
\usepackage[T1]{fontenc}
\begin{document}
\section*{Construction Methods}
\input{Construction_Methods.tex}
\section*{Results: current construction analysis}
\input{Construction_Results.tex}
\clearpage
\begin{thebibliography}{99}
\input{Verified_current_references.tex}
\end{thebibliography}
\end{document}
'''
 (OUT/'manuscript/Current_construction_methods_results.tex').write_text(standalone,encoding='utf-8')
 source=(ROOT/'outputs/Unified_result_candidate_20261023_v2/manuscript/Manuscript_tree_revised.tex').read_text(encoding='utf-8')
 start=source.index(r'\subsection*{Metacell clustering and root mapping}');end=source.index(r'\section*{Results}',start)
 revised=source[:start]+method+'\n'+source[end:]
 start=revised.index(r'\subsection*{Reconstructing distinct root-conditioned trajectories in breast tissue}');end=revised.index(r'\section*{Discussion}',start)
 revised=revised[:start]+results+'\n'+revised[end:]
 # Add missing verified references only. Protected introductory prose remains
 # byte-for-byte untouched, including its legacy claims awaiting later approval.
 additions='\n'.join(t for t in bibliography if t.split('\n')[0] not in revised)
 revised=revised.replace(r'\end{thebibliography}',additions+'\n'+r'\end{thebibliography}')
 warning='% WORKING MANUSCRIPT: construction revised; protected abstract/introduction/root sections retain legacy claims. NOT submission-ready.\n'
 (OUT/'manuscript/Manuscript_with_current_construction_WORKING.tex').write_text(warning+revised,encoding='utf-8')
 # Exact byte-equivalence of the protected prose before construction.
 protected=source[:source.index(r'\subsection*{Metacell clustering and root mapping}')]
 assert (warning+revised).startswith(warning+protected)
 (OUT/'evidence/MANUSCRIPT_SCOPE_AUDIT.json').write_text(json.dumps({'protected_prefix_unchanged':True,'abstract_intro_root_discovery_not_edited':True,'complete_manuscript_submission_ready':False,'reason':'Protected introductory legacy claims and teammate Figure3 artwork need later alignment. No TeX engine is installed; source checked, compilation not claimed.'},indent=2))
 print('Portable sources, native inputs, actual simulations and manuscript assembled.',flush=True)

if __name__=='__main__':main()
