import numpy as np
import pytest
from scipy.special import logsumexp
from plexcoloc.model import evidence, _evidence
from plexcoloc.rank_two import covariance_pair_sum


def test_block_woodbury_matches_dense_correlated_likelihood():
    rng=np.random.default_rng(451)
    p,k=5,4
    r=.6**abs(np.arange(p)[:,None]-np.arange(p))
    c=.2**abs(np.arange(k)[:,None]-np.arange(k))
    se=rng.uniform(.04,.15,(p,k))
    z=rng.normal(size=(p,k))
    noise=np.kron(r,c)
    left=np.diag([.04,.1,0,0]);left[0,1]=left[1,0]=.02
    right=np.diag([0,0,.1,.01]);right[2,3]=right[3,2]=-.008
    priors=rng.normal(size=(2,p))
    ids=(np.array([0,2,3]),np.array([2,4,3]))
    expected=[]
    for j in ids[0]:
        for h in ids[1]:
            if j==h:continue
            a=np.kron(r[:,j,None],np.diag(1/se[j]))
            b=np.kron(r[:,h,None],np.diag(1/se[h]))
            total=noise+a@left@a.T+b@right@b.T
            y=z.ravel()
            bf=.5*(np.linalg.slogdet(noise)[1]-np.linalg.slogdet(total)[1]+
                  y@(np.linalg.solve(noise,y)-np.linalg.solve(total,y)))
            expected.append(bf+priors[0,j]+priors[1,h])
    actual=covariance_pair_sum(z*se,se,c,r,[left],[right],priors,ids)
    assert actual==pytest.approx(logsumexp(expected),abs=1e-10)


@pytest.mark.parametrize('absent',[[],[1,3]])
def test_exhaustive_identity_recovers_linear_sum(absent):
    rng=np.random.default_rng(279)
    b=rng.normal(0,.18,(9,5));s=rng.uniform(.02,.1,b.shape)
    b[:,absent]=s[:,absent]=np.nan
    ann=rng.random(len(b))
    ref=evidence(b,s,annotation=ann)
    actual=_evidence(b,s,r=np.eye(len(b)),annotation=ann,correlated_blocks='woodbury_topk')
    np.testing.assert_allclose(actual,ref,atol=1e-9)


@pytest.mark.parametrize('policy',['woodbury_topk','marginal_product'])
def test_production_lock(policy):
    with pytest.raises(ValueError):
        evidence(np.ones((3,5)),np.ones((3,5)),correlated_blocks=policy)


def test_production_requires_exact_identity():
    c=np.eye(5)
    c[0,4]=c[4,0]=1e-14
    with pytest.raises(ValueError,match='C = I'):
        evidence(np.zeros((3,5)),np.ones((3,5)),c=c)


def test_truncation_keeps_full_space_prior_weights():
    rng=np.random.default_rng(140)
    b=rng.normal(0,.01,(65,5));s=np.full_like(b,.1)
    exact=evidence(b,s)
    restricted=_evidence(b,s,r=np.eye(len(b)),correlated_blocks='woodbury_topk')
    assert 0 < restricted[0] < exact[0]
    np.testing.assert_allclose(restricted[1:],exact[1:],atol=1e-12)
