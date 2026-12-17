"""Conservative exact allele alignment; no undocumented strand complementation."""
import numpy as np,pandas as pd

def align(frame,reference,key='rsid'):
    d=frame.drop_duplicates(key,keep=False).merge(reference,on=key,how='inner')
    keep=((d.ea==d.a1)&(d.oa==d.a2))|((d.ea==d.a2)&(d.oa==d.a1))
    # Ambiguous SNPs require cohort frequency checks not available in every source.
    keep &= ~((d.a1+d.a2).isin(['AT','TA','CG','GC']))
    d=d[keep].copy();d['beta']=d.beta*np.where(d.ea==d.a1,1,-1)
    d=d[np.isfinite(d.beta)&np.isfinite(d.se)&(d.se>0)]
    return d[['idx','beta','se']].set_index('idx')
