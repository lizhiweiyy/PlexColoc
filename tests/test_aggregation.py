import unittest
import numpy as np
from scipy.special import softmax
from plexcoloc.susie_bridge import combine_signal_results as combine

class AggregationTests(unittest.TestCase):
 def setUp(self):
  self.p=np.array([.005,.005,.98,.004,.003,.003]);self.null=np.array([1.,0,0,0,0,0]);self.rows=[{'posterior':self.p},{'posterior':self.null}]
 def test_non_dilution(self):np.testing.assert_allclose(combine(self.rows),self.p)
 def test_empty_invariance(self):np.testing.assert_allclose(combine(self.rows*1+[self.rows[1]]*10),self.p)
 def test_uniform_legacy(self):np.testing.assert_allclose(combine(self.rows,'uniform'),(self.p+self.null)/2)
 def test_single_component_all_modes(self):
  r={'posterior':self.p,'log_evidence':np.log(self.p)}
  for mode in ['uniform','best_causal_pair','log_evidence_weighted','noisy_or_calibrated']:
   np.testing.assert_allclose(combine([r],mode,multiplicity_adjust=True),self.p)
 def test_prior_odds(self):
  p=combine(self.rows,multiplicity_adjust=True)
  self.assertAlmostEqual(p[2:].sum()/p[:2].sum(),self.p[2:].sum()/self.p[:2].sum()/2)
 def test_union_bounds(self):
  d=combine(self.rows,return_details=True)
  self.assertLessEqual(d['P_any_causal_lower_bound'],d['P_any_causal_independence_approx'])
  self.assertLessEqual(d['P_any_causal_independence_approx'],d['P_any_causal_upper_bound'])
  self.assertFalse(d['calibrated_locus_posterior'])
 def test_weighted_stability(self):
  a=np.log(self.p)+10000;b=np.array([0.,-20,-20,-20,-20,-20])
  np.testing.assert_allclose(combine([{'posterior':softmax(x),'log_evidence':x} for x in [a,b]],'log_evidence_weighted'),self.p)
 def test_noisy_null(self):np.testing.assert_array_equal(combine([{'posterior':self.null}]*3,'noisy_or_calibrated'),self.null)
 def test_noisy_certain(self):
  p=np.array([0.,0,1.,0,0,0]);np.testing.assert_array_equal(combine([{'posterior':p}]*3,'noisy_or_calibrated'),p)
 def test_invalid(self):
  for rows in [[],[{'posterior':np.ones(6)}],[{'posterior':[np.nan]*6}]]:
   with self.assertRaises(ValueError):combine(rows)
 def test_bad_mode(self):
  with self.assertRaises(ValueError):combine(self.rows,'wrong')
 def test_permutation(self):np.testing.assert_allclose(combine(self.rows),combine(self.rows[::-1]))
