from pathlib import Path
import sys,time,json,subprocess,tempfile
import numpy as np
from plexcoloc.model import evidence,log_distinct,evidence_signal_pairs
ROOT=Path(__file__).resolve().parents[1];p=int(sys.argv[1]);method=sys.argv[2];dest=Path(sys.argv[3]);base=ROOT/'obj/stageA/ld_000.tsv'
if method.startswith('coloc_') or method=='plex_susie':
 with tempfile.TemporaryDirectory(dir=ROOT/'obj/stageA') as tmp:
  target=Path(tmp)/'timing.tsv'
  subprocess.run(['/usr/local/bin/Rscript',str(ROOT/'scripts/scalability_R.R'),str(base),str(p),method,str(target)],check=True)
  import pandas as pd
  seconds=float(pd.read_csv(target,sep='\t').compute_seconds.iloc[0]);t=time.perf_counter()
  if method=='plex_susie':
   summaries={}
   for k in [0,1,2,4]:
    z=np.loadtxt(str(target)+f'_{k}.tsv',ndmin=2);summaries[k]={'z':z,'se':np.loadtxt(str(target)+f'_{k}_se.tsv',ndmin=2)}
   evidence_signal_pairs(summaries)
  seconds+=time.perf_counter()-t
else:
 rng=np.random.default_rng(880);b=rng.normal(0,.05,(p,5));s=np.full_like(b,.05)
 t=time.perf_counter()
 if method=='plex_analytic':evidence(b,s)
 else:
  # Replace only the distinct sum in the identical six-class model.
  import plexcoloc.model as model
  from scipy.special import logsumexp
  def dense_distinct(a,b):
   dense=a[:,None]+b[None,:];np.fill_diagonal(dense,-np.inf)
   return logsumexp(dense)
  original=model.log_distinct;model.log_distinct=dense_distinct
  result=model.evidence(b,s);model.log_distinct=original
 seconds=time.perf_counter()-t
json.dump({'compute_seconds':seconds},open(dest,'w'))
