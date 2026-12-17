"""SuSiE conditional scores with per-layer external LD diagnostics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import numpy as np

DEFAULT_EXTERNAL_STRATEGY = 'r_mod'

def susie_rss(z,se,ld=None,*,n=None,matched=False,L=3,rscript='Rscript',timeout=600,
              strategy=None, s_thresh=0.15, external=False):
    """Fit one allele-harmonized layer and return conditional z and SE matrices.

    Mark an in-sample LD matrix with matched=True, or an external reference
    with external=True. R_mod is the simulation-frozen default. Gate accepts
    a mismatch cutoff. kriging_flags are one-based variant indices from R.
    Passing n=+inf explicitly requests susieR's large-sample approximation.
    """
    if strategy is None:
        strategy=DEFAULT_EXTERNAL_STRATEGY
    z=np.asarray(z,float);se=np.asarray(se,float)
    if z.ndim!=1 or z.shape!=se.shape or not len(z) or np.any(~np.isfinite(z+se)) or np.any(se<=0):
        raise ValueError('Finite z and positive SE vectors required')
    if L<1 or int(L)!=L:raise ValueError('L must be a positive integer')
    if n is not None and (np.isnan(n) or n<=0):
        raise ValueError('Positive sample size or explicit positive infinity required')
    if ld is None or n is None or n<100:
        return dict(z=z[None],se=se[None],mode='marginal_no_ld_or_small_n',converged=True)
    if external and (matched or strategy not in ('gate','r_mod')):
        raise ValueError('External LD requires an LD-safe strategy and matched=False')
    if not 0 <= s_thresh <= 1 or strategy not in ('cs_only','naive','gate','r_mod'):
        raise ValueError('Invalid LD strategy or threshold')
    if not (matched or external):raise ValueError('Explicit matched cohort-native LD required')
    ld=np.asarray(ld,float)
    if ld.shape!=(len(z),len(z)) or not np.isfinite(ld).all() or np.max(np.abs(ld))>1+1e-8 or not np.allclose(ld,ld.T) or not np.allclose(np.diag(ld),1):raise ValueError('Invalid LD')
    with TemporaryDirectory(prefix='plexcoloc_') as tmp:
        p=Path(tmp)
        for name,x in [('z',z),('se',se),('ld',ld)]:np.savetxt(p/(name+'.tsv'),x,delimiter='\t')
        run=subprocess.run([rscript,str(Path(__file__).parent/'r/plexcoloc_susie.R'),tmp,str(n),str(L),strategy,str(s_thresh)],capture_output=True,text=True,timeout=timeout)
        if run.returncode:raise RuntimeError('susieR failed: '+run.stderr[-4000:])
        out={key:np.loadtxt(p/('out_'+key+'.tsv'),ndmin=2) for key in ['z','se','alpha','lbf']}
        status=json.loads((p/'status.json').read_text())
        status['kriging_flags']=np.atleast_1d(status['kriging_flags']).tolist()
        out.update(status,mode='susieR::susie_rss',r_stderr=run.stderr)
        if status['ld_fallback']:
            out['mode']='marginal_ld_mismatch'
        if strategy!='naive' and (status['credible_sets']<=1 or not status['converged']):
            out.update(z=z[None],se=se[None])
        if not out['converged']:out['mode']='marginal_susie_nonconverged'
        return out

def combine_signal_results(results, mode='best_causal_pair', *,
                           multiplicity_adjust=False, return_details=False):
    """Summarize conditional combinations, not independent observations.

    best_causal_pair returns the complete six-class posterior of the combination
    with largest causal mass (first input breaks ties). This is a selected-pair
    summary, NOT a calibrated locus posterior. uniform reproduces v1.0.
    log_evidence_weighted is descriptive: conditional residual datasets differ,
    so their marginal evidences are not a common-data Bayesian model mixture.
    noisy_or_calibrated is an experimental independence approximation; its name
    does not imply empirical or theoretical calibration for overlapping pairs.

    multiplicity_adjust divides the M2--M5 prior odds by the number of supplied
    combinations, including empty ones. It cannot guarantee frequentist FDR.
    Exact null components leave the unadjusted best-pair summary unchanged;
    adding tests intentionally changes multiplicity-adjusted summaries.

    Details include Frechet bounds treating the supplied probabilities as
    common-space marginals, and an independence union score. The conditional
    fits do not establish that common-space interpretation.
    The latter is not an identified probability of any causal signal.
    """
    from scipy.special import logsumexp, softmax
    if not results:
        raise ValueError('No component results')
    valid_modes = {'best_causal_pair', 'uniform', 'log_evidence_weighted',
                   'noisy_or_calibrated'}
    if mode not in valid_modes:
        raise ValueError('Unknown aggregation mode')
    p = np.asarray([r['posterior'] for r in results], float)
    if (p.shape != (len(results), 6) or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(1), 1)):
        raise ValueError('Finite normalized six-class posteriors required')
    ev = None
    if mode == 'log_evidence_weighted':
        ev = np.asarray([r['log_evidence'] for r in results], float)
        if (ev.shape != p.shape or np.any(np.isnan(ev))
                or np.any(np.isposinf(ev)) or not np.isfinite(logsumexp(ev, axis=1)).all()):
            raise ValueError('Valid log evidence required')
        if not np.allclose(softmax(ev, axis=1), p):
            raise ValueError('Evidence and posterior disagree')
    if multiplicity_adjust:
        p = p.copy()
        p[:, 2:] /= len(results)
        p /= p.sum(1, keepdims=True)
        if ev is not None:
            ev = ev.copy()
            ev[:, 2:] -= np.log(len(results))
    causal = p[:, 2:].sum(1)
    selected = int(np.argmax(causal))
    def union(x):
        with np.errstate(divide='ignore'):
            return -np.expm1(np.log1p(-np.clip(x, 0, 1)).sum(axis=0))
    any_score = float(union(causal))
    if mode == 'best_causal_pair':
        post = p[selected].copy()
    elif mode == 'uniform':
        post = p.mean(0)
    elif mode == 'log_evidence_weighted':
        post = softmax(logsumexp(ev, axis=1)) @ p
    else:
        post = np.zeros(6)
        shares = union(p[:, 2:])
        if shares.sum() > 0:
            post[2:] = any_score * shares / shares.sum()
        noncausal = p[selected, :2]
        if noncausal.sum() > 0:
            post[:2] = (1 - any_score) * noncausal / noncausal.sum()
    details = dict(posterior=post, mode=mode, selected_index=selected,
                   selected_components=results[selected].get('components'),
                   n_combinations=len(results), multiplicity_adjust=multiplicity_adjust,
                   P_any_causal_independence_approx=any_score,
                   P_any_causal_lower_bound=float(causal.max()),
                   P_any_causal_upper_bound=float(min(1., causal.sum())),
                   calibrated_locus_posterior=False)
    return details if return_details else post
