"""Replay the archived code on the identical inputs to verify the original comparator."""
import importlib.util
import p0_score as s
import pandas as pd,numpy as np
from multiprocessing import Pool
spec=importlib.util.spec_from_file_location('plexcoloc.archived','archive/20261216_p0_singletons/src/plexcoloc/model.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
s.evidence=old.evidence
s.evidence_signal_pairs=old.evidence_signal_pairs
if __name__=='__main__':
    d=pd.read_table(s.OUT/'stageA_800_p0_benchmark.tsv').query('recomputed')
    jobs=list(d[['set','id']].drop_duplicates().itertuples(index=False,name=None))
    with Pool(5) as pool: x=pd.DataFrame([r for a in pool.map(s.sim,jobs) for r in a])
    v=d[['set','id','method','PP_focal_any_original','peak_original','top_snp_original']].merge(x,on=['set','id','method'],validate='one_to_one')
    v['abs_delta']=abs(v.PP_focal_any_original-v.PP_focal_any)
    v['same_peak']=v.peak.eq(v.peak_original)&v.top_snp.eq(v.top_snp_original)
    print(v.groupby(['set','method']).agg({'abs_delta':'max','same_peak':'sum'}))
    v.to_csv(s.D/'sim_replay.tsv',index=False,sep='\t')
