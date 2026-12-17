"""Replay frozen Stage A.6 components and score new finite-N components."""
from bib_scores import (baseline_rows,REAL,OBJ,OUT,LAYERS,evidence_signal_pairs,combine_signal_results,evidence)
import numpy as np,pandas as pd,json
from pathlib import Path
from multiprocessing import Pool
from scipy.special import logsumexp
import sys
D=OBJ/'p0'
def sim(job):
    group,i=job
    path=Path('obj/stageA6')/group/str(i)
    if group=='matched':
        a=np.load(f'obj/stageA/locus_{i:03}.npz')
        b,s=a['beta'],a['se']
        ids=np.load(f'obj/stageA/block_{i%100:03}.npz',allow_pickle=True)['ids']
    else:
        a=pd.read_table(path/'data.tsv')
        ids=a.snp.values
        b=np.full((len(a),5),np.nan)
        s=b.copy()
        for k in LAYERS:
            b[:,k]=a[f'b{k}']
            s[:,k]=a[f's{k}']
    ann=dict(consequence=np.where(a['annotation']==1,'missense_variant','intron_variant'),spliceai=a['splice'],cleavage=a['splice'])
    rows=[]
    for tag in ('marginal','r_mod'):
        if tag=='marginal':
            summ={k:dict(z=(b[:,k]/s[:,k])[None],se=s[:,k][None]) for k in LAYERS}
        else:
            summ={k:{key:np.loadtxt(path/f'r_mod.{k}.{key}.tsv',ndmin=2) for key in ('z','se')} for k in LAYERS}
        fit=combine_signal_results(evidence_signal_pairs(summ,annotation=ann),return_details=True)
        bb=np.full_like(b,np.nan)
        ss=bb.copy()
        for k,j in fit['selected_components'].items():
            ss[:,k]=summ[k]['se'][j]
            bb[:,k]=ss[:,k]*summ[k]['z'][j]
        cv={}
        evidence(bb,ss,annotation=ann,variant_diagnostics=cv)
        peak=np.argmax(logsumexp(list(cv.values()),axis=0))
        p=fit['posterior']
        rows.append(dict(set=group,id=i,method='PlexColoc_'+('v1.1_r_mod' if tag=='r_mod' else tag),
                         PP_focal_any=sum(p[2:]),peak=peak,top_snp=ids[peak],**{f'PP_M{k}':x for k,x in enumerate(p)}))
    return rows

def real(job):
    group,gene,trait=job
    src=(REAL if group=='real' else OBJ/'finn')/gene
    path=D/group/gene
    path.mkdir(parents=True,exist_ok=True)
    for key in ('metadata.json','regional.tsv'):
        dest=path/key
        if not dest.exists():dest.symlink_to((src/key).resolve())
    if trait in ('LDL_C','Triglycerides'):path=src
    rows=baseline_rows(path)
    return pd.DataFrame(rows).assign(set=group,gene=gene,status='ok')

if __name__=='__main__':
    if sys.argv[1]=='sim':
        jobs=[(g,i) for g,n in [('matched',600),('stress',200)] for i in range(n)]
        with Pool(5) as pool: new=pd.DataFrame([x for rows in pool.map(sim,jobs) for x in rows])
        old=pd.read_table(OUT/'stageA_sota_comparison.tsv')
        keys=['set','id','method']
        d=old.merge(new,on=keys,how='left',suffixes=('_original',''),validate='one_to_one')
        assert len(d)==7200 and d.PP_focal_any.notna().sum()==1600
        d['recomputed']=d.PP_focal_any.notna()
        for key in ['PP_focal_any','peak','top_snp']:
            d[key]=d[key].combine_first(d[key+'_original'])
        d.loc[d.recomputed,'status']='ok (1.1.1 replay)'
        d.to_csv(OUT/'stageA_800_p0_benchmark.tsv',sep='\t',index=False)
    else:
        h=pd.read_table(OUT/'stageB2_sota_9methods.tsv')[['gene','trait']].drop_duplicates()
        jobs=[('real',g,t) for g,t in h.values]+[('finn',g,'AAA_FinnGen') for g in h.loc[h.trait=='AAA','gene']]
        todo=[j for j in jobs if not (D/f'{j[0]}_{j[1]}.tsv').exists() and (j[2] in ('LDL_C','Triglycerides') or (D/'pairwise'/f'{j[0]}_{j[1]}.tsv').exists())]
        def save(job):
            real(job).to_csv(D/f'{job[0]}_{job[1]}.tsv',sep='\t',index=False)
        with Pool(4) as pool:pool.map(save,todo)
        print(len(todo))
