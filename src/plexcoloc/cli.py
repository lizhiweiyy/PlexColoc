"""Command-line entry points use explicit local files only."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from .model import evidence
from .null_cov import estimate_null_cov_genomewide

def main(argv=None):
    p=argparse.ArgumentParser(prog='plexcoloc');p.add_argument('--version',action='version',version='plexcoloc 1.1.1')
    sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('input',help='NPZ with beta,se; optional c,annotation');run.add_argument('--output',required=True);run.add_argument('--susie',action='store_true');run.add_argument('--matched-ld',action='store_true');run.add_argument('--rscript',default='Rscript')
    run.add_argument('--external-ld',action='store_true')
    run.add_argument('--ld-strategy',choices=['cs_only','gate','r_mod'])
    run.add_argument('--s-thresh',type=float,default=.15)
    nc=sub.add_parser('estimate-cnull');nc.add_argument('input',help='NPY SNP by layer z');nc.add_argument('--output',required=True);nc.add_argument('--genomewide',action='store_true');nc.add_argument('--independent',action='store_true');nc.add_argument('--non-overlapping',action='store_true')
    bench=sub.add_parser('benchmark');bench.add_argument('--project',required=True);bench.add_argument('--phase',choices=['prepare','simulate','r','score','stress','scalability','report','all'],default='all')
    a=p.parse_args(argv)
    if a.command=='run':
        with np.load(a.input,allow_pickle=False) as d:
            diag={};annotation=d['annotation'] if 'annotation' in d else None;c=d['c'] if 'c' in d else None
            if a.susie:
                from .susie_bridge import susie_rss,combine_signal_results
                from .model import evidence_signal_pairs
                summaries={};ld=d['ld'] if 'ld' in d else None
                for k in range(5):
                    if not np.any(np.isfinite(d['beta'][:,k])):continue
                    nn=np.broadcast_to(d['n'],(5,))[k] if 'n' in d else None
                    rr=ld[k] if ld is not None and ld.ndim==3 else ld
                    summaries[k]=susie_rss(d['beta'][:,k]/d['se'][:,k],d['se'][:,k],rr,n=nn,matched=a.matched_ld,external=a.external_ld,rscript=a.rscript,
                                           strategy=a.ld_strategy,s_thresh=a.s_thresh)
                results=evidence_signal_pairs(summaries,c=c,annotation=annotation)
                aggregation=combine_signal_results(results,return_details=True)
                post=aggregation.pop('posterior')
                diag.update(aggregation)
                diag.update(n_combinations=len(results),layers={str(k):{**{name:v.get(name) for name in ('mode','converged','s_hat','ld_fallback','credible_sets','kriging_flags')},'n_components':len(v['z'])} for k,v in summaries.items()})
            else:
                ev=evidence(d['beta'],d['se'],c=c,annotation=annotation,diagnostics=diag);post=softmax(ev)
        result={f'PP_M{i}':float(v) for i,v in enumerate(post)};result.update(PP_Causal=float(post[2:].sum()),Therapeutic_Polarity_Alert=float(post[3]),diagnostics=diag)
        Path(a.output).write_text(json.dumps(result,indent=2))
    elif a.command=='estimate-cnull':
        c,diag=estimate_null_cov_genomewide(np.load(a.input),independent=a.independent,genomewide=a.genomewide,non_overlapping=a.non_overlapping)
        Path(a.output).write_text(json.dumps({'C_null':c.tolist(),'diagnostics':diag},indent=2))
    else:
        import subprocess,sys,os
        root=Path(a.project).resolve();env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        phases={'prepare':[sys.executable,'scripts/prepare_stageA.py'],'simulate':[sys.executable,'scripts/simulate_stageA.py'],'r':['Rscript','scripts/benchmark_real_R.R',str(root)],'score':[sys.executable,'scripts/score_stageA.py'],'stress':[sys.executable,'scripts/stress_stageA.py'],'scalability':[sys.executable,'scripts/scalability_stageA.py'],'report':[sys.executable,'scripts/report_stageA.py']}
        for phase in phases if a.phase=='all' else [a.phase]:subprocess.run(phases[phase],cwd=root,env=env,check=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
