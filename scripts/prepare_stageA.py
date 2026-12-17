import os
"""Read-only local PLINK/Excel extraction. No network operations."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import openpyxl
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'obj/stageA';OUT.mkdir(exist_ok=True,parents=True)
BASE=Path(os.environ.get('PLEXCOLOC_REF_EUR', './data/g1000_eur/g1000_eur'))
n=sum(1 for _ in open(str(BASE)+'.fam')); assert n==503
assert open(str(BASE)+'.bed','rb').read(3)==b'\x6c\x1b\x01'
# Five widely spaced windows/chromosome, within observed chromosome span.
ends={};count=0
for chunk in pd.read_csv(str(BASE)+'.bim',sep=r'\s+',header=None,usecols=[0,3],chunksize=500000):
 for c,g in chunk.groupby(0):
  if str(c).isdigit() and 1<=int(c)<=22:ends[int(c)]=int(g[3].max())
 count+=len(chunk)
targets={c:np.linspace(2e6,ends[c]-3e6,7)[1:-1].astype(int) for c in ends}
candidates={ (c,k):[] for c in ends for k in range(5)};offset=0
for chunk in pd.read_csv(str(BASE)+'.bim',sep=r'\s+',header=None,chunksize=500000,dtype={0:str,1:str}):
 for c in range(1,23):
  sub=chunk[chunk[0]==str(c)]
  for k,start in enumerate(targets[c]):
   g=sub[(sub[3]>=start)&(sub[3]<start+1000000)]
   candidates[c,k].extend((int(idx),str(row[1]),int(row[3]),str(row[4]),str(row[5])) for idx,row in g.iterrows())
bed=np.memmap(str(BASE)+'.bed',mode='r',dtype='uint8',offset=3,shape=(count,(n+3)//4))
lookup=np.array([0,np.nan,1,2]);manifest=[]
# Round-robin assures representation on all 22 autosomes.
for k in range(5):
 for c in range(1,23):
  cand=candidates[c,k]
  if not cand:continue
  ix=np.array([x[0] for x in cand]);raw=bed[ix]
  geno=lookup[((raw[:,:,None] >> (2*np.arange(4)))&3).reshape(len(ix),-1)[:,:n]].T
  af=np.nanmean(geno,axis=0)/2;mac=2*np.minimum(af,1-af)*np.isfinite(geno).sum(0)
  ok=(mac>=5)&(np.mean(np.isfinite(geno),axis=0)>.98)
  good=np.where(ok)[0]
  if len(good)<300:continue
  # Even genomic spacing within each window, no LD-dependent scenario selection.
  good=good[np.linspace(0,len(good)-1,350).astype(int)] if len(good)>=350 else good
  g=geno[:,good];g=np.where(np.isfinite(g),g,np.nanmean(g,axis=0));g-=g.mean(0);g/=g.std(0,ddof=1)
  ld=g.T@g/(n-1);maf=np.minimum(af[good],1-af[good]);bid=len(manifest)
  variants=[cand[i] for i in good]
  np.savez_compressed(OUT/f'block_{bid:03}.npz',ld=ld,genotype=g,maf=maf,ids=np.array([v[1] for v in variants]),pos=np.array([v[2] for v in variants]),mac=mac[good])
  manifest.append(dict(block=bid,chrom=c,start=variants[0][2],end=variants[-1][2],p=len(good),min_mac=float(mac[good].min()),n=n))
  if len(manifest)==100:break
 if len(manifest)==100:break
assert len(manifest)==100
pd.DataFrame(manifest).to_csv(ROOT/'results/stageA/ld_blocks.tsv',sep='\t',index=False)
# Local anchors: retain source rows, allele frequencies, and effect amplitudes.
anchors=[];audit=[]
for filename,sheet in [('Sun_2023_Nature_UKBPPP_SuppTables.xlsx','ST10'),('Ferkingstad_2021_NatGenet_PlasmaPQTL_SuppTables.xlsx','ST08')]:
 path=Path(os.environ.get('PLEXCOLOC_REF_STAGE2', './data/stage2_multimodal'))/filename
 w=openpyxl.load_workbook(path,read_only=True,data_only=True);rows=w[sheet].iter_rows(values_only=True);header=None
 for rownum,row in enumerate(rows,1):
  names=[' '.join(str(v).lower().split()) if v is not None else '' for v in row]
  if header is None:
   if any('beta' in x or 'effect' in x for x in names) and any('freq' in x or 'maf' in x for x in names):
    header=names;print(filename,'headers',list(enumerate(names)),flush=True)
   continue
  if 'Sun_' in filename:
   bi=next((i for i,v in enumerate(header) if v=='beta'),None)
   fi=next((i for i,v in enumerate(header) if 'a1freq' in v.replace(' ','') or 'a1 freq' in v),None)
  else:bi=header.index('beta in sd (unadj.)');fi=header.index('maf (%)')
  if bi is None or fi is None:continue
  try:
   beta=abs(float(row[bi]));f=float(row[fi])/(100 if 'Ferking' in filename else 1);maf=min(f,1-f)
  except (ValueError,TypeError):continue
  if .25<=beta<=1.10 and .005<=maf<=.5:anchors.append(dict(source=filename,sheet=sheet,row=rownum,beta=beta,maf=maf))
 w.close();audit.append(dict(file=str(path),size=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
pd.DataFrame(anchors).to_csv(OUT/'anchors.tsv',sep='\t',index=False)
json.dump(dict(inputs=audit,n_anchors=len(anchors),seed=2512026,plink_n=n,plink_variants=count),open(ROOT/'results/stageA/input_audit.json','w'),indent=2)
print('prepared',len(manifest),'blocks',len(anchors),'anchors',flush=True)
