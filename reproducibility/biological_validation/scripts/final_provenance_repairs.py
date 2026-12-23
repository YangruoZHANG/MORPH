"""Correct source pointers and typesetting metadata, without changing observations."""
from complete_delivery import *
import re,xml.etree.ElementTree as ET
def main():
 # Carry source records and original analysis code, without duplicating large raw matrices.
 dest=O/'reproducibility/project_dependencies'
 for p in A.glob('*.py'):copy(p,dest/'audit_code'/p.name)
 for label,parent in [('audit',A),('followup',T)]:
  for p in parent.glob('*.md'):copy(p,O/'reproducibility/prior_reports'/label/p.name)
  for p in parent.glob('*MANIFEST*.csv'):
   if p.stat().st_size<2_000_000:copy(p,O/'reproducibility/prior_reports'/label/p.name)
 # Correct metric-definition links to the actual fourteen-family index.
 m=pd.read_csv(O/'BIOLOGICAL_RESULTS_MASTER_TABLE.csv')
 for token,definition in [('07_gse242330','SCORE09'),('NEW_EXTERNAL_REFERENCE','SCORE13'),('MainB_C_branch','SCORE11'),('R2_INTERMEDIATE','SCORE12'),('controlled_','SCORE14'),('dataset_programme_summary','SCORE08'),('R2_supplemental','SCORE08')]:m.loc[m.source_table.str.contains(token), 'definition_id']=definition
 m.to_csv(O/'BIOLOGICAL_RESULTS_MASTER_TABLE.csv',index=False)
 c=pd.read_csv(O/'MANUSCRIPT_CLAIM_EVIDENCE_MATRIX.csv');c.loc[c.claim_id.eq('C14'),'source']='reproducibility/prior_reports/followup/SOURCE_TUMOUR_SUBTYPE_AUDIT.md';c.to_csv(O/'MANUSCRIPT_CLAIM_EVIDENCE_MATRIX.csv',index=False)
 # Import bibliography author spellings from the cached primary records; no guessed names.
 cached=O/'reproducibility/reference_sources';authors={}
 root=ET.parse(cached/'PUBMED.response')
 for p in root.findall('.//PubmedArticle'):
  vals=[]
  for a in p.findall('.//Article/AuthorList/Author'):
   last=a.findtext('LastName');first=a.findtext('ForeName');coll=a.findtext('CollectiveName')
   if last:vals.append(last+(', '+first if first else ''))
   elif coll:vals.append('{'+coll+'}')
  authors['PMID'+p.findtext('.//PMID')]=vals
 for i in range(4):
  j=json.loads((cached/f'CROSSREF_{i}.response').read_text(encoding='utf8'))['message'];vals=[]
  for a in j.get('author',[]):
   if a.get('family'):vals.append(a['family']+(', '+a['given'] if a.get('given') else ''))
   elif a.get('name'):vals.append('{'+a['name']+'}')
  authors['DOI'+str(i)]=vals
 p=O/'BIOLOGICAL_VALIDATION_REFERENCES.bib';s=p.read_text(encoding='utf8')
 for key,vals in authors.items():
  pattern=r'(@article\{'+key+r',\n.*?\n  author = \{)(.*?)(\},\n)'
  s=re.sub(pattern,lambda m:m.group(1)+' and '.join(vals)+m.group(3),s,flags=re.S)
 p.write_text(s,encoding='utf8')
 # Add verified citations into both manuscript reading/TeX formats.
 rationale='The ECM panel spans procollagen processing (PCOLCE), extracellular matrix context (FBLN1), and matrix proteolysis (MMP2/MMP1). The B-cell panel combines secretory ER function (MZB1/DERL3), differentiation-associated transcription (PRDM1), plasma-cell-associated receptors (TNFRSF17/SLAMF7), and TENT5C-dependent immunoglobulin RNA regulation. The epithelial panel combines lipid synthesis/desaturation (FASN/SCD), cholesterol synthesis context (SQLE), and cargo export (SEC24A). Function does not imply a gene drives the inferred trajectory; the marker-reference audit distinguishes direct experiments, expression association and species/tissue limits.'
 p=O/'FINAL_MANUSCRIPT_METHODS.md';s=p.read_text(encoding='utf8');s+='\n\n'+rationale+'\n\nOriginal source records: [plasma-cell integrative reference](https://pubmed.ncbi.nlm.nih.gov/38643512/), [GSE194123](https://pubmed.ncbi.nlm.nih.gov/35202088/), [breast atlas](https://pubmed.ncbi.nlm.nih.gov/34493872/), [Xenium sample study](https://doi.org/10.1038/s41467-023-43458-x). Gene-specific primary references and scope are given in BIOLOGICAL_MARKER_REFERENCE_AUDIT.csv.\n';p.write_text(s,encoding='utf8')
 # Use actual DOI from cached specimen record rather than relying on remembered DOI in Markdown.
 actual=json.loads((cached/'CROSSREF_3.response').read_text(encoding='utf8'))['message']['DOI'];s=p.read_text(encoding='utf8').replace('10.1038/s41467-023-43458-x',actual);p.write_text(s,encoding='utf8')
 p=O/'FINAL_MANUSCRIPT_METHODS.tex';s=p.read_text(encoding='utf8');s+='\n\n'+rationale.replace('_',r'\_')+r' \cite{PMID7523404,DOI0,PMID25469981,PMID1392165,PMID21093319,PMID30257949,PMID15772984,PMID28817638,PMID16449189,DOI1,PMID8022791,PMID29849946,PMID18728668,PMID23580231}.'+'\n'+r'External source studies are documented in \cite{PMID38643512,PMID35202088,PMID31889146,PMID16707453,PMID31907974,PMID22751464,PMID27396337,PMID34493872,PMID35852797,DOI3}.'+'\n';p.write_text(s,encoding='utf8')
 labels=[]
 for c in ['R0-b0','R1-b0','R2-b0']:
  for cond in ['full_features','held14']:
   for method in ['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir']:labels.append(dict(cohort=c,condition=cond,method=method,independent_ordered_biological_truth='NOT_AVAILABLE',independent_label_metric='N/A',reason='No independently ordered state label for this Xenium cohort; R2 clinical labels constrain MORPH edges, identity conditions all cohorts; do not score these as independent ground truth'))
 pd.DataFrame(labels).to_csv(O/'final_statistics/INDEPENDENT_LABEL_APPLICABILITY.csv',index=False)
 write('reproducibility/DELIVERY_LIMITATIONS.md','''# Exact limitations of this handoff

All numerical tables and figure candidates are frozen to their stated scope. The current machine has no discoverable LaTeX engine, so TeX fragments were checked structurally but not compiled here. They are fragments, not a new manuscript; bibliography formatting and final figure numbers must be integrated with the journal manuscript. PNG/PDF/SVG/TIFF outputs were generated and inspected. PLOS figure requirements were verified from its official page; final editorial acceptance is not implied.

The original count-to-state extraction was checked against real raw files during this task; portable replay uses packaged true raw-stage gene counts/depths, actual member-level count/depth examples, and the complete Nuclear evaluation matrix. Float32 normalization caches are replayed with 1e-6 tolerance, not a false exact 1e-12 guarantee. Full raw molecule reassignment or reference-download extraction requires the original large sources in provenance manifests.

Every new ordering label and all 25,704 planned score rows are present. CellRank terminal GPCCA on R2 failed at the protocol timeout in both feature conditions; shared DPT order is not an inferred CellRank terminal result. An initial R2 Palantir attempt was interrupted due to disabled JIT; its native JIT resume and amendment are explicit. Runtime records span incomplete/resumed runs and cannot support speed superiority. No independent ordered state ground truth exists for these three Xenium cohorts; identity or R2 stage constraints are not independent evaluation labels. Full de novo multi-root design B and R0/R2 topology-perturbation ensembles are NOT_RUN.
''')
 print('Definition/source links, bibliography and annotation applicability audited',flush=True)
if __name__=='__main__':main()
