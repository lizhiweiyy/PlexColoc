import numpy as np,pandas as pd,sys
from scipy.special import softmax
from plexcoloc.model import evidence,evidence_signal_pairs
from plexcoloc.susie_bridge import combine_signal_results
from pathlib import Path
D=Path('obj/bib_closure/p0')
if sys.argv[1]=='_v110':
    import importlib.util
    spec=importlib.util.spec_from_file_location('plexcoloc.archived','archive/20261216_p0_singletons/src/plexcoloc/model.py')
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    evidence,evidence_signal_pairs=old.evidence,old.evidence_signal_pairs
elif sys.argv[1] not in ('prepare',''):
    raise ValueError("Expected prepare, _v110 or empty suffix")
rng=np.random.default_rng(20261216)
rows=[]
for i,target in enumerate(np.linspace(6,15,50)):
    a=np.load(f'obj/stageA/block_{i:03}.npz')
    r,g=a['ld'],a['genotype']
    s=np.load(f'obj/stageA/locus_{i:03}.npz')['se']
    j=int(rng.integers(len(s)))
    z=g.T@rng.normal(size=(len(g),5))/np.sqrt(len(g)-1)
    z[:,4]+=r[:,j]*(target-z[j,4])/r[j,j]
    z[:,3]=np.nan
    p=softmax(evidence(z*s,s))
    row=dict(block=i,j=j,snp=a['ids'][j],z4=z[j,4],max_abs_z4=max(abs(z[:,4])),PP_marginal=sum(p[2:]))
    if sys.argv[1]=='prepare':
        np.savetxt(D/f'z{i}.tsv',np.column_stack([z,s]),delimiter='\t')
        continue
    summ={k:{key:np.loadtxt(D/f'{i}.{k}.{key}.tsv',ndmin=2) for key in ('z','se')} for k in (0,1,2,4)}
    pairs=evidence_signal_pairs(summ)
    post=combine_signal_results(pairs)
    rows.append(dict(**row,n_pairs=len(pairs),PP_Causal=sum(post[2:]),**{f'PP_M{m}':v for m,v in enumerate(post)}))
if rows:
    d=pd.DataFrame(rows)
    output=Path('results/bib_closure/gwas_only_50_check'+sys.argv[1]+'.tsv')
    if output.exists():
        pd.testing.assert_frame_equal(d,pd.read_table(output,float_precision='round_trip'),check_exact=True)
    else:
        d.to_csv(output,sep='\t',index=False)
    print(d.describe().T, (d.PP_Causal>=.9).sum(),(d.PP_Causal>=.5).sum())
