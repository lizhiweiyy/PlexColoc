"""Isolate the v1.1.1 change using pre-fairN decompositions."""
from p0_score import *
def bridge(job):
    group,gene=job
    path=(REAL if group=='real' else OBJ/'finn')/gene
    return dict(set=group,gene=gene,PP_v111_original_N=baseline_rows(path)[1]['PP_Causal'])
if __name__=='__main__':
    a=pd.read_table(OUT/'stageB2_sota_9methods.tsv').query('method=="PlexColoc_v1.1_full" and trait not in ["LDL_C","Triglycerides"]')
    jobs=[('real',g) for g in a.gene]+[('finn',g) for g in a[a.trait=='AAA'].gene]
    with Pool(3) as pool:pd.DataFrame(pool.map(bridge,jobs)).to_csv(D/'bridge.tsv',sep='\t',index=False)
