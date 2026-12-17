import numpy as np
import pytest
from scipy.special import softmax,logsumexp
from plexcoloc.model import evidence,OMEGA,GWAS_OMEGA

def bf(z,se,scales):
    t=(np.array(scales)[:,None]/se)**2
    return np.exp(.5*(z*z*t/(1+t)-np.log1p(t))).mean(0)

@pytest.mark.parametrize("k",[2,3,4])
def test_singleton(k):
    b=np.full((1,5),np.nan)
    s=b.copy()
    b[:,k]=.12
    s[:,k]=.01
    ev=evidence(b,s)
    assert ev[0]==pytest.approx(np.log1p(1e-4*bf(12,.01,GWAS_OMEGA if k==4 else OMEGA)[0]))
    assert np.isneginf(ev[1:]).all()

def test_gwas_only_without_splicing():
    z=np.zeros((100,5))
    s=np.full_like(z,.02)
    z[:,3]=s[:,3]=np.nan
    z[20,4]=15
    d={}
    ev=evidence(z*s,s,diagnostics=d)
    assert softmax(ev)[2:].sum()<.05
    expected=bf(z[:,2],.02,OMEGA)*bf(z[:,4],.02,GWAS_OMEGA)
    assert ev[4]==pytest.approx(np.log(1e-5*expected.sum()))
    assert len(d['distinct_components'])==16
    assert all(x['left_layers'] and x['right_layers'] for x in d['distinct_components'])
    z[:,2]=s[:,2]=np.nan
    assert evidence(z*s,s)[4]==-np.inf
