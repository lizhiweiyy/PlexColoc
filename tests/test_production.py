import unittest,tempfile,subprocess,sys,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,softmax
from plexcoloc import estimate_null_cov_genomewide,variant_priors,susie_rss
from plexcoloc.model import evidence,log_distinct,mvn_logbf,evidence_signal_pairs,OMEGA
from plexcoloc.rank_two import pruned_rank_two

class ProductionTests(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(72);self.b=self.rng.normal(0,.1,(12,5));self.s=np.full((12,5),.05)
 def test_legacy_estimator_cis_guard(self):
  from plexcoloc.model import estimate_null
  c,d=estimate_null(self.rng.normal(size=(45,5)));np.testing.assert_array_equal(c,np.eye(5))
 def test_cis_guard(self):
  c,d=estimate_null_cov_genomewide(self.rng.normal(size=(45,5)),independent=True,genomewide=True);np.testing.assert_array_equal(c,np.eye(5));self.assertEqual(d['reason'],'insufficient_null_snps')
 def test_independence_guard(self):
  c,d=estimate_null_cov_genomewide(np.zeros((3000,5)),genomewide=True);self.assertEqual(d['mode'],'diagonal_fallback')
 def test_genomewide_guard(self):
  c,d=estimate_null_cov_genomewide(np.zeros((3000,5)),independent=True);self.assertEqual(d['mode'],'diagonal_fallback')
 def test_nonoverlap_guard(self):
  c,d=estimate_null_cov_genomewide(np.zeros((3000,5)),independent=True,genomewide=True,non_overlapping=True);self.assertEqual(d['reason'],'non_overlapping_cohorts')
 def test_minimum_cannot_weaken(self):
  with self.assertRaises(ValueError):estimate_null_cov_genomewide(np.zeros((3000,5)),min_snps=30)
 def test_truncated_count(self):
  z=np.zeros((2100,5));z[:200,0]=3
  c,d=estimate_null_cov_genomewide(z,independent=True,genomewide=True);self.assertEqual(d['n_null'],1900)
 def test_covariance_recovery(self):
  c=np.array([[1,.4],[.4,1]]);z=self.rng.multivariate_normal([0,0],c,10000)
  est,d=estimate_null_cov_genomewide(z,independent=True,genomewide=True);self.assertLess(abs(est[0,1]-.4),.04);self.assertEqual(d['mode'],'genomewide_truncated_mle')
 def test_zero_prior(self):np.testing.assert_array_equal(variant_priors(n=10),np.ones((10,6)))
 def test_prior_mean(self):np.testing.assert_allclose(variant_priors(self.rng.random(50)).mean(0),1)
 def test_prior_annotation_channels(self):
  p=variant_priors({'consequence':['missense_variant','intron_variant'],'alphamissense':[.9,.1],'rsa':[.8,.1],'spliceai':[.9,0],'cleavage':[1,0],'sift':[.1,.9],'polyphen':[.9,.1]});self.assertTrue(np.all(p[0,[1,3,5]]>p[1,[1,3,5]]));np.testing.assert_allclose(p.mean(0),1)
 def test_missing_prior(self):np.testing.assert_allclose(variant_priors({'sift':[np.nan,np.nan]}),1)
 def test_bad_prior(self):
  with self.assertRaises(ValueError):variant_priors({'rsa':[2.]})
 def test_distinct_huge(self):self.assertAlmostEqual(log_distinct([10000,0],[10000,0]),10000+np.log(2))
 def test_distinct_single(self):self.assertEqual(log_distinct([1],[2]),-np.inf)
 def test_distinct_random(self):
  a=self.rng.normal(size=30);b=self.rng.normal(size=30);m=a[:,None]+b;np.fill_diagonal(m,-np.inf);self.assertAlmostEqual(log_distinct(a,b),logsumexp(m))
 def test_partial_missing_rejected(self):
  self.b[0,0]=np.nan
  with self.assertRaises(ValueError):evidence(self.b,self.s)
 def test_all_missing_rejected(self):
  with self.assertRaises(ValueError):evidence(self.b*np.nan,self.s)
 def test_negative_se(self):
  self.s[0,0]=-1
  with self.assertRaises(ValueError):evidence(self.b,self.s)
 def test_correlated_rejected(self):
  c=np.full((5,5),.3);np.fill_diagonal(c,1)
  with self.assertRaises(ValueError):evidence(self.b,self.s,c=c)
 def test_mismatched_base_rejected(self):
  c=np.full((5,5),.3);np.fill_diagonal(c,1)
  with self.assertRaisesRegex(ValueError,'base measure'):evidence(self.b,self.s,c=c,correlated_blocks='marginal_product')
 def test_fixed_scale_ablation(self):self.assertFalse(np.allclose(evidence(self.b,self.s),evidence(self.b,self.s,gwas_scales=OMEGA)))
 def test_mvn_zero_prior(self):np.testing.assert_allclose(mvn_logbf(self.b,self.s,np.eye(5),np.zeros((5,5))),0)
 def test_susie_fallback(self):self.assertEqual(susie_rss(self.b[:,0],self.s[:,0])['z'].shape,(1,12))
 def test_susie_small_n(self):self.assertIn('small_n',susie_rss(self.b[:,0],self.s[:,0],np.eye(12),n=50)['mode'])
 def test_susie_unmatched(self):
  with self.assertRaises(ValueError):susie_rss(self.b[:,0],self.s[:,0],np.eye(12),n=500)
 def test_real_susie_two_signals(self):
  p=40;r=.65**abs(np.arange(p)[:,None]-np.arange(p));z=r[:,10]*18+r[:,12]*15
  out=susie_rss(z,np.ones(p)*.02,r,n=1000,matched=True,rscript='/opt/R/4.5.0/bin/Rscript');self.assertEqual(out['mode'],'susieR::susie_rss');self.assertGreaterEqual(len(out['z']),2);self.assertTrue(np.isfinite(out['z']).all())
 def test_susie_residual_scale(self):
  z=np.zeros(40);z[10]=18;z[20]=15
  out=susie_rss(z,np.ones(40)*.02,np.eye(40),n=1000,matched=True,rscript='/opt/R/4.5.0/bin/Rscript')
  peaks=np.argmax(out['alpha'],axis=1)
  a=out['z'][np.where(peaks==10)[0][0],20]
  b=out['z'][np.where(peaks==20)[0][0],10]
  self.assertLess(abs(a),1);self.assertLess(abs(b),1)
  self.assertGreater(out['se'][0,10],.02)
 def test_rank_two_density(self):
  from plexcoloc.model import pair_logbf
  c=np.array([[1,.3],[.3,1]]);r=np.array([[1,.7],[.7,1]])
  z=np.array([[1.,2.],[.5,-1.]]);se=np.ones_like(z)*.1
  v=np.array([1.,0.]);w=np.array([0.,1.]);a=.2*v/.1;b=.1*w/.1
  ci=np.linalg.inv(c);q=np.array([a@ci@z[0],b@ci@z[1]])
  g=np.array([[a@ci@a,.7*a@ci@b],[.7*b@ci@a,b@ci@b]])
  expected=.5*(q@np.linalg.solve(np.eye(2)+g,q)-np.linalg.slogdet(np.eye(2)+g)[1])
  self.assertAlmostEqual(pair_logbf(z,se,c,r,v,w,.2,.1)[0,1],expected)
 def test_all_signal_combinations(self):
  out=evidence_signal_pairs({0:{'z':np.zeros((2,12)),'se':self.s[:,:2].T},4:{'z':np.zeros((3,12)),'se':np.ones((3,12))*.05}});self.assertEqual(len(out),6)
 def test_rank_two_full(self):
  d=pruned_rank_two(self.b/self.s,self.s,np.eye(5),np.eye(12),[1,0,0,0,0],[0,0,0,0,1],.4,.08);self.assertTrue(d['exact_full_space']);self.assertEqual(d['retained_pairs'],132)
 def test_rank_two_pruned_lower(self):
  args=(self.b/self.s,self.s,np.eye(5),np.eye(12),[1,0,0,0,0],[0,0,0,0,1],.4,.08)
  self.assertLessEqual(pruned_rank_two(*args,top_k=2)['log_sum'],pruned_rank_two(*args)['log_sum'])
 def test_cli_end_to_end(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);np.savez(p/'in.npz',beta=self.b,se=self.s)
   subprocess.run([sys.executable,'-m','plexcoloc','run',str(p/'in.npz'),'--output',str(p/'out.json')],check=True)
   out=json.loads((p/'out.json').read_text());self.assertAlmostEqual(sum(out[f'PP_M{i}'] for i in range(6)),1)
 def test_cli_susie_fallback(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);np.savez(p/'in.npz',beta=self.b,se=self.s)
   subprocess.run([sys.executable,'-m','plexcoloc','run',str(p/'in.npz'),'--susie','--output',str(p/'out.json')],check=True)
   out=json.loads((p/'out.json').read_text());self.assertEqual(out['diagnostics']['n_combinations'],1)
 def test_cli_cov_guard(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);np.save(p/'z.npy',self.b)
   subprocess.run([sys.executable,'-m','plexcoloc','estimate-cnull',str(p/'z.npy'),'--output',str(p/'out.json')],check=True)
   self.assertEqual(json.loads((p/'out.json').read_text())['diagnostics']['mode'],'diagonal_fallback')
if __name__=='__main__':unittest.main()
