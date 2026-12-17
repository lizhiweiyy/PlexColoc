"""Woodbury evidence for selected ordered pairs of distinct variants."""
import numpy as np
from scipy.special import logsumexp
from .model import pair_logbf,single_logbf

def pruned_rank_two(z,se,c,ld,v,w,omega1,omega2,top_k=None):
    z=np.asarray(z,float);se=np.asarray(se,float);ld=np.asarray(ld,float);p=len(z)
    if z.ndim!=2 or z.shape!=se.shape or ld.shape!=(p,p):raise ValueError('Incompatible inputs')
    if top_k is not None and (not isinstance(top_k,int) or top_k<2):raise ValueError('top_k must be >=2')
    a=single_logbf(z,se,c,np.asarray(v),omega1);b=single_logbf(z,se,c,np.asarray(w),omega2)
    ids=np.arange(p) if top_k is None else np.unique(np.r_[np.argsort(a)[-top_k:],np.argsort(b)[-top_k:]])
    terms=pair_logbf(z[ids],se[ids],c,ld[np.ix_(ids,ids)],np.asarray(v),np.asarray(w),omega1,omega2)
    return {'log_sum':float(logsumexp(terms)),'indices':ids,'retained_pairs':len(ids)*(len(ids)-1),'all_pairs':p*(p-1),'exact_full_space':len(ids)==p,'truncated_lower_bound':len(ids)<p}


def covariance_pair_sum(beta, se, c, ld, left, right, priors, candidates):
    """Ordered distinct-site sum for two independent multivariate effect priors.

    Whiten each site's effect prior separately. The off-diagonal information
    block is R[j,k] A_j.T C^-1 B_k. This is the block Woodbury generalization
    of pair_logbf, retaining the full-rank biological covariance mixtures.
    Each grid entry is a covariance on the observed traits.
    """
    j, k = candidates
    ci = np.linalg.inv(c)
    z = beta / se
    r = ld[np.ix_(j, k)]
    weighted = priors[0][j,None] + priors[1][None,k]
    weighted = np.where(j[:,None] == k[None,:], -np.inf, weighted)

    def factors(grid, ids):
        for U in grid:
            eig, vec = np.linalg.eigh(U)
            active = eig > 0
            L = vec[:,active] * np.sqrt(eig[active])
            A = L[None,:,:] / se[ids,:,None]
            yield A

    terms = []
    for a in factors(left, j):
        for b in factors(right, k):
            na, nb = a.shape[-1], b.shape[-1]
            # Both rank-one factors are the exact scalar helper, including LD.
            if na == nb == 1:
                both = np.union1d(j,k)
                v = a[0,:,0]*se[j[0]]
                w = b[0,:,0]*se[k[0]]
                joint = pair_logbf(z[both],se[both],c,ld[np.ix_(both,both)],v,w,1.,1.)
                logbf = joint[np.ix_(np.searchsorted(both,j), np.searchsorted(both,k))]
            else:
                at = a.swapaxes(-1,-2) @ ci
                bt = b.swapaxes(-1,-2) @ ci
                h = np.eye(na) + at @ a
                g = np.eye(nb) + bt @ b
                q = (at @ z[j,:,None])[...,0]
                t = (bt @ z[k,:,None])[...,0]
                # Schur complement of the left block; empty factors cancel.
                cross = r[:,:,None,None]*(at[:,None] @ b[None,:])
                hinv = np.linalg.inv(h)
                hq = (hinv @ q[...,None])[...,0]
                schur = g[None] - cross.swapaxes(-1,-2) @ hinv[:,None] @ cross
                y = t[None] - (cross.swapaxes(-1,-2) @ hq[:,None,:,None])[...,0]
                # Small SPD systems use the same vectorized Cholesky kernel as
                # the single-site Bayes factor.
                from .model import _chol_quadratic_logdet
                if nb:
                    quad, logdet = _chol_quadratic_logdet(schur,y)
                else:
                    quad = logdet = 0.
                logbf = .5*((q*hq).sum(-1)[:,None]-np.linalg.slogdet(h)[1][:,None]+quad-logdet)
            terms.append(logsumexp(logbf + weighted))
    return float(logsumexp(terms)-np.log(len(terms)))
