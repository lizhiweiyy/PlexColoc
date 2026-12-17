from pathlib import Path
import subprocess,time,os,json,sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/stageA';rows=[]
dense_only='--dense-only' in sys.argv
if dense_only:
 old=pd.read_csv(OUT/'scalability_runtime_memory.tsv',sep='\t');rows=old[old.method!='dense_distinct_reference'].to_dict('records')
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(ROOT/'src'))
for p in [200,500,1000,2000,5000]:
 for method in ['plex_analytic','plex_susie','coloc_abf','coloc_susie','dense_distinct_reference']:
  if dense_only and method!='dense_distinct_reference':continue
  if method=='dense_distinct_reference' and p>1000:continue
  dest=OUT/f'scale_{p}_{method}.json';rss=OUT/f'scale_{p}_{method}.resource';log=OUT/f'scale_{p}_{method}.log';t=time.perf_counter()
  with open(log,'w') as fh:
   run=subprocess.run(['/usr/bin/time','-f','%e\t%M','-o',str(rss),sys.executable,str(ROOT/'scripts/scalability_worker.py'),str(p),method,str(dest)],env=env,stdout=fh,stderr=fh,timeout=3600)
  timing=rss.read_text().strip().splitlines()[-1].split('\t')
  rows.append(dict(p=p,method=method,wall_seconds=time.perf_counter()-t,compute_seconds=json.load(open(dest))['compute_seconds'] if run.returncode==0 else None,peak_rss_mb=float(timing[-1])/1024,threads=1,status='ok' if run.returncode==0 else 'failed',memory_scope='GNU_time_max_process_including_children_not_concurrent_sum',ld_design='block_diagonal_repeated_real_LD',replicate=1))
  pd.DataFrame(rows).to_csv(OUT/'scalability_runtime_memory.tsv',sep='\t',index=False);print(p,method,rows[-1]['status'],flush=True)
