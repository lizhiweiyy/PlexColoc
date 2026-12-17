from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import entropy
from plexcoloc.model import evidence, _evidence
from plexcoloc.null_cov import estimate_null_cov_genomewide
ROOT=Path(__file__).resolve().parents[1];OBJ=ROOT/'obj/stageA';OUT=ROOT/'results/stageA';rng=np.random.default_rng(2512042)
rows=[]
for truth in range(6):
 for i in range(20):
  lid=truth*100+i;d=np.load(OBJ/f'locus_{lid:03}.npz');b=d['beta'].copy();s=d['se'].copy();post=softmax(evidence(b,s,annotation=d['annotation']))
  drop=1 if i<10 else 2;b[:,drop]=np.nan;s[:,drop]=np.nan;p=softmax(evidence(b,s,annotation=d['annotation']))
  rows.append(dict(locus=lid,truth=truth,dropped_layer='Soma' if drop==1 else 'eQTL',entropy_complete=entropy(post),entropy_missing=entropy(p),entropy_delta=entropy(p)-entropy(post),brier_complete=np.sum((post-np.eye(6)[truth])**2),brier_missing=np.sum((p-np.eye(6)[truth])**2),PP_Causal=p[2:].sum(),**{f'PP_M{k}':p[k] for k in range(6)},method='PlexColoc_marginal'))
pd.DataFrame(rows).to_csv(OUT/'stress_missing_layers.tsv',sep='\t',index=False)
rows=[];diags=[]
for rho,total in [(0.,134),(.3,133),(.5,133)]:
 c=np.full((5,5),rho);np.fill_diagonal(c,1);chol=np.linalg.cholesky(c)
 null=rng.normal(size=(12000,5))@chol.T
 est,diag=estimate_null_cov_genomewide(null,independent=True,genomewide=True)
 diags.append(dict(rho=rho,estimate=est.tolist(),diagnostics=diag))
 for i in range(total):
  block=np.load(OBJ/f'block_{i%100:03}.npz');g=block['genotype'];r=block['ld'];maf=block['maf'];p=len(maf)
  n=np.array([35000,35000,500,500,200000]);se=1/np.sqrt(2*maf[:,None]*(1-maf[:,None])*n);eff=np.zeros((p,5))
  composite=bool(i%2);j=rng.integers(p)
  if composite:eff[j,:2]=rng.uniform(.25,1.1)
  z=r@(eff/se)+g.T@(rng.normal(size=(len(g),5))@chol.T)/np.sqrt(len(g)-1)
  b=z*se;b[:,3]=np.nan;se[:,3]=np.nan
  for label,cc in [('diagonal',np.eye(5)),('estimated',est)]:
   if label=='diagonal':
    ev=evidence(b,se)
   else:
    ev=_evidence(b,se,c=cc,r=r,correlated_blocks='woodbury_topk')
   pp=softmax(ev)
   rows.append(dict(locus=f'{rho}_{i}',rho_null=rho,null_type='composite_active_pqtl' if composite else 'global',method=label,PP_Causal=pp[2:].sum(),false_causal_0_5=int(pp[2:].sum()>=.5),false_causal_0_9=int(pp[2:].sum()>=.9),estimated_rho=np.mean(est[np.triu_indices(5,1)]),covariance_error=float(np.linalg.norm(cc-c)),distinct_policy='exact_independent' if label=='diagonal' else 'woodbury_topk_research_only',**{f'PP_M{k}':pp[k] for k in range(6)}))
 print('overlap completed',rho,total,flush=True)
pd.DataFrame(rows).to_csv(OUT/'stress_sample_overlap.tsv',sep='\t',index=False)
json.dump(diags,open(OUT/'stress_cnull_diagnostics.json','w'),indent=2)
