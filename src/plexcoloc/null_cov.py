"""Guarded genome-wide error correlation estimation; never learn from a cis window."""
import logging
import numpy as np
from .model import _estimate_null_truncated

def estimate_null_cov_genomewide(z, *, independent=False, genomewide=False,
                                  non_overlapping=False, min_snps=2000, threshold=2.):
    z=np.asarray(z,float)
    if z.ndim!=2 or z.shape[1]<1: raise ValueError('Expected SNP by layer matrix')
    if min_snps<2000 or threshold!=2: raise ValueError('Require >=2000 null SNPs and |z|<2')
    keep=np.all(np.isfinite(z)&(abs(z)<threshold),axis=1)
    diagnostic={'n_input':len(z),'n_null':int(keep.sum()),'minimum':min_snps}
    reason=('non_overlapping_cohorts' if non_overlapping else
            'not_genomewide_independent' if not (independent and genomewide) else
            'insufficient_null_snps' if keep.sum()<min_snps else None)
    if reason:
        diagnostic.update(mode='diagonal_fallback',reason=reason)
        logging.getLogger(__name__).warning('C_null=I: %s (%d null SNPs)',reason,keep.sum())
        return np.eye(z.shape[1]),diagnostic
    # Pairwise truncation likelihood uses each pair's eligible SNPs; the guard is stricter.
    c,counts=_estimate_null_truncated(z,threshold)
    diagnostic.update(mode='genomewide_truncated_mle',reason=None,pair_counts=counts.tolist())
    return c,diagnostic
