import unittest
import numpy as np
from scipy.special import logsumexp
from plexcoloc.model import (mvn_logbf,covariance_components,molecular_covariance,
    evidence,_evidence,log_distinct,OMEGA,GWAS_OMEGA)

class V03Tests(unittest.TestCase):
 def test_exact_mvn_full_error_covariance(self):
  rng=np.random.default_rng(303)
  c=np.full((5,5),.3);np.fill_diagonal(c,1)
  b=rng.normal(size=(9,5));s=rng.uniform(.01,.3,(9,5))
  for components in covariance_components().values():
   for mol,disease in components:
    for om in OMEGA:
     for og in GWAS_OMEGA if disease else [0]:
      u=om**2*mol;u[4,4]=og**2
      got=mvn_logbf(b,s,c,u);expected=[]
      for y,se in zip(b,s):
       noise=c*np.outer(se,se);total=noise+u
       expected.append(.5*(np.linalg.slogdet(noise)[1]-np.linalg.slogdet(total)[1]+y@(np.linalg.solve(noise,y)-np.linalg.solve(total,y))))
      np.testing.assert_allclose(got,expected,rtol=1e-10,atol=1e-8)
 def test_decoupling_and_grid_product(self):
  rng=np.random.default_rng(30);b=rng.normal(size=(7,5));s=rng.uniform(.04,.2,(7,5));c=np.eye(5)
  mol=covariance_components()[3][0][0]
  joint=[];a=[];g=[]
  for om in OMEGA:
   a.append(mvn_logbf(b[:,:4],s[:,:4],c[:4,:4],om**2*mol[:4,:4]))
   for og in GWAS_OMEGA:
    u=om**2*mol;u[4,4]=og**2;joint.append(mvn_logbf(b,s,c,u))
  for og in GWAS_OMEGA:g.append(mvn_logbf(b[:,4:],s[:,4:],c[4:,4:],np.array([[og**2]])))
  np.testing.assert_allclose(logsumexp(joint,axis=0)-np.log(9),logsumexp(a,axis=0)+logsumexp(g,axis=0)-np.log(9),atol=1e-10)
  # Disease sign has no constraint when errors are independent.
  flipped=b.copy();flipped[:,4]*=-1
  np.testing.assert_allclose(evidence(b,s),evidence(flipped,s),atol=1e-10)
 def test_missing_eqtl_identifiability(self):
  rng=np.random.default_rng(31);b=rng.normal(size=(12,5));s=np.ones_like(b)*.05
  b[:,[2,3]]=np.nan;s[:,[2,3]]=np.nan
  ev=evidence(b,s,annotation=np.zeros(12));self.assertAlmostEqual(ev[2],ev[3],places=10)
  components=covariance_components();keep=[0,1,4]
  np.testing.assert_array_equal(components[2][0][0][np.ix_(keep,keep)],components[3][0][0][np.ix_(keep,keep)])
 def test_positive_definite_active_molecular_blocks(self):
  for components in covariance_components().values():
   for u,_ in components:
    active=np.diag(u)>0
    self.assertGreater(np.linalg.eigvalsh(u[np.ix_(active,active)]).min(),0)
    np.testing.assert_array_equal(u[4],np.zeros(5))
 def test_flexible_ratio_no_rank_one_penalty(self):
  u=covariance_components()[2][0][0]*1.2**2;u[4,4]=.02**2
  b=np.array([[.8,1.1,.65,0,.016]]);s=np.full_like(b,.005)
  self.assertGreater(mvn_logbf(b,s,np.eye(5),u)[0],40000)
 def test_covariance_factorization_enumeration(self):
  rng=np.random.default_rng(32);b=rng.normal(size=(13,3))*.1;s=np.full_like(b,.05)
  a=mvn_logbf(b[:,:2],s[:,:2],np.eye(2),np.array([[.16,.12],[.12,.16]]))
  g=mvn_logbf(b[:,2:],s[:,2:],np.eye(1),np.array([[.0064]]))
  brute=a[:,None]+g[None,:];np.fill_diagonal(brute,-np.inf)
  self.assertAlmostEqual(log_distinct(a,g),logsumexp(brute),places=11)
 def test_full_error_covariance_grid_in_evidence(self):
  rng=np.random.default_rng(33);b=rng.normal(size=(8,5))*.1;s=rng.uniform(.03,.1,(8,5));c=np.full((5,5),.3);np.fill_diagonal(c,1)
  mol=covariance_components()[2][0][0];values=[]
  for om in OMEGA:
   for og in GWAS_OMEGA:
    u=om**2*mol;u[4,4]=og**2;values.append(mvn_logbf(b,s,c,u))
  expected=logsumexp(values)-np.log(9)+np.log(1e-5)
  self.assertAlmostEqual(_evidence(b,s,c=c,r=np.eye(len(b)),composites=False,correlated_blocks='woodbury_topk')[2],expected,places=9)
 def test_complete_distinct_pool_against_quadratic_enumeration(self):
  rng=np.random.default_rng(34);b=rng.normal(size=(4,5))*.1;s=rng.uniform(.04,.1,(4,5));details={}
  ev=evidence(b,s,diagnostics=details);terms=[]
  for pair in details['distinct_components']:
   vals=[]
   for side in ['left','right']:
    layers=pair[side+'_layers'];mol=np.array(pair[side+'_molecular_covariance']);active=np.array(layers)
    grid=[]
    for om in OMEGA:
     for og in GWAS_OMEGA if 4 in layers else [0]:
      u=om**2*mol;u[4,4]=og**2
      grid.append(mvn_logbf(b[:,active],s[:,active],np.eye(len(active)),u[np.ix_(active,active)]))
    vals.append(logsumexp(grid,axis=0)-np.log(len(grid)))
   joint=vals[0][:,None]+vals[1][None,:];np.fill_diagonal(joint,-np.inf)
   terms.append(logsumexp(joint))
  expected=np.logaddexp(0,logsumexp(terms)-np.log(len(terms))+2*np.log(1e-4))
  for k in (2,3,4):
   scales=GWAS_OMEGA if k==4 else OMEGA
   t=(np.asarray(scales)[:,None]/s[:,k])**2
   bf=.5*((b[:,k]/s[:,k])**2*t/(1+t)-np.log1p(t))
   expected=np.logaddexp(expected,logsumexp(bf)-np.log(len(scales))+np.log(1e-4))
  self.assertAlmostEqual(ev[0],expected,places=10)
  self.assertTrue(any(p['left_layers']==[0,1] and p['right_layers']==[2,4] for p in details['distinct_components']))
if __name__=='__main__':unittest.main()
