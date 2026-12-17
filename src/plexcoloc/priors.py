"""Fixed, continuous annotation priors, normalized to mean one per mechanism.

Missing annotations are neutral. Scores are priors, not functional validation.
SIFT is inverted (0 is damaging); all other numeric scores increase with severity.
"""
import numpy as np
from scipy.special import logsumexp

SEVERITY={'missense_variant':.7,'stop_gained':1.,'frameshift_variant':1.,
          'splice_acceptor_variant':.9,'splice_donor_variant':.9,
          'synonymous_variant':.05,'intron_variant':0.}

def variant_priors(annotation=None,n=None):
    if annotation is None:
        if n is None or n<1: raise ValueError('Positive n required')
        return np.ones((n,6))
    if not isinstance(annotation,dict):
        a=np.asarray(annotation,float)
        if a.ndim!=1 or not np.all(np.isfinite(a)): raise ValueError('Finite annotation vector required')
        scores=a[:,None]*np.array([0,1.2,0,.3,0,1.2])
    else:
        lengths={len(v) for v in annotation.values()}
        if len(lengths)!=1: raise ValueError('Annotation columns must have equal length')
        n=lengths.pop()
        def col(key,invert=False):
            a=np.asarray(annotation.get(key,np.full(n,np.nan)),float)
            if np.any(np.isfinite(a)&((a<0)|(a>1))): raise ValueError(key+' outside [0,1]')
            return np.nan_to_num(1-a if invert else a,nan=0.)
        sev=np.array([max((SEVERITY.get(t,0.) for t in str(v).split('&')),default=0.) for v in annotation.get('consequence',['']*n)])
        damage=np.maximum.reduce([col('alphamissense'),col('sift',True),col('polyphen'),sev])
        surface=col('rsa');splice=col('spliceai');cleavage=col('cleavage')
        scores=np.zeros((n,6));scores[:,1]=1.2*sev+.6*surface
        scores[:,3]=.3*sev+splice+cleavage
        scores[:,5]=1.2*damage
    if len(scores)==0: raise ValueError('No variants')
    return np.exp(scores-logsumexp(scores,axis=0)+np.log(len(scores)))
