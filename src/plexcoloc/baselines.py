import numpy as np
from scipy.special import logsumexp,softmax
from .model import log_distinct

def abf(z,se,w=.16):
    t=w*w/(se*se);return .5*(z*z*t/(1+t)-np.log1p(t))

def coloc(beta,se,r,annotation,p1=1e-4,p2=1e-4,p12=1e-5,delete=True):
    keep=np.ones(len(beta),bool)
    if delete and np.any(annotation==1): keep=~np.any(r[:,annotation==1]**2>=.8,axis=1)
    x=abf(beta[keep,0]/se[keep,0],se[keep,0]);y=abf(beta[keep,4]/se[keep,4],se[keep,4])
    if not len(x):return 0.
    a=logsumexp(x);b=logsumexp(y);shared=logsumexp(x+y)
    diff=log_distinct(x,y)
    return float(softmax([0,np.log(p1)+a,np.log(p2)+b,np.log(p1*p2)+diff,np.log(p12)+shared])[-1])

def sign_blind(beta,se):
    # Independent diagonal-effect prior shared at a single SNP; sign-blind.
    # Comparable single-SNP MVBF baseline, not an implementation of HyPrColoc.
    logs=[]
    for w in (.04,.16,.64): logs.append(abf(beta/se,se,w).sum(1))
    shared=logsumexp(logs)-np.log(3*len(beta))
    return float(softmax([0,shared])[1])
