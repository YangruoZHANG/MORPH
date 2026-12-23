from pathlib import Path
import sys,json,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;R=O.parents[1];B=R/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(R/'validation/external_biology'))
from run_all import paths
P=paths(R)
for c in ['R0-b0','R2-b0']:
 p=P[c];print(c,p)
 for f in p.parent.glob('*.csv'):
  d=pd.read_csv(f,nrows=2);print(f.name,d.columns.tolist(),d.to_dict('records'))
print('catalog',pd.read_csv(P['catalog']).to_dict('records'))
for p in [B/'data/target_states.parquet',P['cells'],P['units']]:
 d=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p);print(p.name,d.shape,d.columns.tolist());print(d.head(2).to_string())
print('cached refs',[(str(p.relative_to(R)),p.stat().st_size) for p in (B/'data/external_references').glob('*176078*')])
