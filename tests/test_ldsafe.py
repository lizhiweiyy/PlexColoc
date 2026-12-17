import numpy as np
from plexcoloc.susie_bridge import susie_rss

R='/opt/R/4.5.0/bin/Rscript'
def test_single_cs_raw_scores():
    z=np.zeros(36)
    z[12]=28.
    se=np.linspace(.01,.035,len(z))
    fit=susie_rss(z,se,np.eye(len(z)),n=1500,matched=True,rscript=R)
    assert fit['credible_sets']==1
    np.testing.assert_array_equal(fit['z'],z[None])
    np.testing.assert_array_equal(fit['se'],se[None])

def test_external_gate_and_shrinkage():
    z=np.zeros(30)
    z[:2]=[30,-20]
    r=.7**abs(np.arange(30)[:,None]-np.arange(30))
    se=np.ones(30)*.02
    fit=susie_rss(z,se,r,n=2000,external=True,strategy='gate',s_thresh=.15,rscript=R)
    assert fit['s_hat']>.15 and fit['ld_fallback']
    np.testing.assert_array_equal(fit['z'],z[None])
    mod=susie_rss(z,se,r,n=2000,external=True,strategy='r_mod',rscript=R)
    assert mod['s_hat']==fit['s_hat'] and not mod['ld_fallback']
    assert np.isfinite(mod['z']).all()

def test_noncredible_row_excluded_and_both_r_copies_agree():
    import subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    main=root/'R/plexcoloc_susie.R'
    assert main.read_bytes()==(root/'src/plexcoloc/r/plexcoloc_susie.R').read_bytes()
    subprocess.run([R,'-e',"""
source("R/plexcoloc_susie.R")
f <- list(alpha=diag(3),mu=diag(c(1,100,2)),sets=list(cs_index=c(1,3)),
          converged=TRUE,lbf_variable=diag(3),lbf=rep(1,3))
z <- c(2,3,4)
n <- 101
x <- conditional_scores(f,z,rep(1,3),diag(3),n)
v <- z*sqrt((n-1)/(z^2+n-2))
stopifnot(isTRUE(all.equal(x$z[1,],v-c(0,0,20))),
          isTRUE(all.equal(x$z[2,],v-c(10,0,0))))
f$sets$cs_index <- integer()
stopifnot(identical(drop(conditional_scores(f,z,rep(1,3),diag(3),n)$z),z))
"""],cwd=root,check=True)

def test_shared_variant_weights_integrate_to_class_evidence():
    from scipy.special import logsumexp
    from plexcoloc.model import evidence
    rng=np.random.default_rng(125)
    b=rng.normal(0,.1,(24,5))
    se=np.full_like(b,.05)
    b[:,3]=np.nan
    weights={}
    ev=evidence(b,se,variant_diagnostics=weights)
    assert set(weights)=={2,3,4,5}
    for m,w in weights.items():
        np.testing.assert_allclose(logsumexp(w),ev[m])
