from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from plexcoloc.model import evidence,evidence_signal_pairs,OMEGA,log_distinct
from plexcoloc.susie_bridge import combine_signal_results
from plexcoloc.baselines import abf
from plexcoloc.null_cov import estimate_null_cov_genomewide
ROOT=Path(__file__).resolve().parents[1];OBJ=ROOT/'obj/stageA';OUT=ROOT/'results/stageA'
meta=pd.read_csv(OUT/'sim600_manifest.tsv',sep='\t');rows=[];component_rows=[]
cnull,cdiag=estimate_null_cov_genomewide(np.empty((0,5)),non_overlapping=True)
json.dump(cdiag,open(OUT/'core_cnull_diagnostics.json','w'),indent=2)
for m in meta.to_dict('records'):
 lid=m['locus'];d=np.load(OBJ/f'locus_{lid:03}.npz');b=d['beta'];s=d['se'];n=len(b)
 annotation={'consequence':np.where(d['annotation']==1,'missense_variant','intron_variant'),'spliceai':d['splice'],'cleavage':d['splice']}
 # Non-overlapping cohort simulation: the guarded estimator returns exact I.
 for method,kwargs in [('PlexColoc_marginal',{})]:
  args={'annotation':annotation};args.update(kwargs);post=softmax(evidence(b,s,**args))
  rows.append(dict(locus=lid,method=method,**{f'PP_M{i}':post[i] for i in range(6)},PP_Causal=post[2:].sum(),Therapeutic_Polarity_Alert=post[3],status='ok'))
 summaries={};nonconverged=0
 for k in [0,1,2,4]:
  file=OBJ/'r_components'/f'{lid:03}_{k}_z.tsv'
  if not file.exists():raise RuntimeError(f'Missing real-R components {file}')
  state=pd.read_csv(OBJ/'r_components'/f'{lid:03}_{k}_status.tsv',sep='\t');nonconverged+=int(not state.converged.iloc[0])
  z=np.loadtxt(file,ndmin=2);summaries[k]={'z':z,'se':np.loadtxt(OBJ/'r_components'/f'{lid:03}_{k}_se.tsv',ndmin=2)}
 result=evidence_signal_pairs(summaries,annotation=annotation,c=cnull)
 aggregation=combine_signal_results(result,return_details=True)
 post=aggregation['posterior']
 rows.append(dict(locus=lid,method='PlexColoc_full',**{f'PP_M{i}':post[i] for i in range(6)},PP_Causal=post[2:].sum(),Therapeutic_Polarity_Alert=post[3],status='marginal_fallback_nonconvergence' if nonconverged else 'selected_conditional_pair_not_locus_posterior',n_nonconverged_layers=nonconverged,n_combinations=len(result),P_any_causal_independence_approx=aggregation['P_any_causal_independence_approx'],P_any_causal_lower_bound=aggregation['P_any_causal_lower_bound'],P_any_causal_upper_bound=aggregation['P_any_causal_upper_bound']))
 for method,kwargs in [('PlexColoc_ablation_fixed_scale',{'gwas_scales':OMEGA}),('PlexColoc_ablation_no_distinct',{'composites':False}),('PlexColoc_ablation_no_prior',{'annotation':None})]:
  args={'annotation':annotation,'c':cnull};args.update(kwargs)
  ablated=evidence_signal_pairs(summaries,**args);ap=combine_signal_results(ablated)
  rows.append(dict(locus=lid,method=method,**{f'PP_M{i}':ap[i] for i in range(6)},PP_Causal=ap[2:].sum(),Therapeutic_Polarity_Alert=ap[3],status='marginal_fallback_nonconvergence' if nonconverged else 'selected_conditional_pair_not_locus_posterior',n_nonconverged_layers=nonconverged,n_combinations=len(ablated)))
 for i,res in enumerate(result):component_rows.append(dict(locus=lid,combination=i,components=json.dumps(res['components']),**{f'PP_M{k}':res['posterior'][k] for k in range(6)},**{f'log_evidence_M{k}':res['log_evidence'][k] for k in range(6)}))
 # Sign-blind shared-SNP diagonal-effect MVBF, not the HyPrColoc software.
 lb=[]
 for k in [0,1,2,4]:lb.append(logsumexp([abf(b[:,k]/s[:,k],s[:,k],w) for w in [.02,.08,.25,.4,1.2]],axis=0)-np.log(5))
 mol=np.sum(np.array(lb[:3]),axis=0);gw=lb[3]
 ev=[0,logsumexp(mol)+np.log(1e-4),logsumexp(gw)+np.log(1e-4),log_distinct(mol,gw)+np.log(1e-8),logsumexp(mol+gw)+np.log(1e-5)]
 rows.append(dict(locus=lid,method='sign_blind_mvbf',PP_Causal=softmax(ev)[-1],status='mechanism_not_identifiable'))
 if lid%20==0:print('scored',lid,flush=True)
r=pd.read_csv(OUT/'real_R_predictions.tsv',sep='\t');allrows=pd.concat([pd.DataFrame(rows),r],ignore_index=True).merge(meta,on='locus',validate='many_to_one')
assert len(allrows)==6000 and allrows[['locus','method']].duplicated().sum()==0
allrows.to_csv(OUT/'sim600_predictions.tsv.gz',sep='\t',index=False)
pd.DataFrame(component_rows).to_csv(OUT/'sim600_signal_combinations.tsv.gz',sep='\t',index=False)
