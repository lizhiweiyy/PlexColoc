from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'obj/stageA';rng=np.random.default_rng(2512026)
anchors=pd.read_csv(OUT/'anchors.tsv',sep='\t');manifest=[]
for bi in range(100):
 block=np.load(OUT/f'block_{bi:03}.npz');r=block['ld'];g=block['genotype'];maf=block['maf'];p=len(maf)
 np.savetxt(OUT/f'ld_{bi:03}.tsv',r,delimiter='\t',fmt='%.10g')
 for family in range(6):
  lid=family*100+bi;anchor=anchors.iloc[rng.integers(len(anchors))];amp=float(anchor.beta)
  j=int(np.argmin(abs(maf-float(anchor.maf))+rng.uniform(0,.02,p)))
  n=np.array([35000,35000,500,500,200000.]);effects=np.zeros((p,5));ann=np.zeros(p);splice=np.zeros(p);subtype='';j2=-1;r2=np.nan
  # Ratio interval is intersected with the requested absolute GWAS interval.
  gw=rng.uniform(max(.02,amp/40),min(.12,amp/5));gw*=rng.choice([-1,1])
  rho=rng.uniform(.8,.95)
  mol=amp*np.array([1,np.clip(rho+np.sqrt(1-rho*rho)*rng.normal(0,.15),.6,1.15),1])
  mol=np.clip(mol,.25,1.10)
  if family in (2,3):
   pre_lo=max(.02,mol.max()/40);pre_hi=min(.12,mol.min()/5)
   if not pre_lo<=abs(gw)<=pre_hi:gw=np.sign(gw)*(pre_lo+pre_hi)/2
   # Canonicalize through the manifest's CSV parser: repeated eigenvalues make
   # NumPy's SVD sampling sensitive to a one-ulp parameter serialization change.
   from io import StringIO
   pars=pd.read_csv(StringIO(f"rho,amp\n{rho},{amp}\n")).iloc[0]
   effect_rng=np.random.default_rng(2522026+lid);effect_cov=np.full((3,3),pars.rho);np.fill_diagonal(effect_cov,1)
   mol=np.clip(pars.amp*np.exp(.15*effect_rng.multivariate_normal(np.zeros(3),effect_cov)),.25,1.10)
  if family==1:
   subtype='Olink' if bi<35 else 'Soma' if bi<70 else 'Anti' if bi<90 else 'Dual'
   effects[j,:2]=dict(Olink=[amp,0],Soma=[0,amp],Anti=[amp,-amp],Dual=[amp,amp])[subtype]
   ann[j]=float(bi%10<7)
  elif family in (2,3):
   effects[j,[0,1,2]]=mol;effects[j,4]=gw
   if family==3:effects[j,2]*=-1;splice[j]=float(bi<40)
   else:ann[j]=float(bi<10)
  elif family==4:
   n[2]=rng.integers(300,801);effects[j,2]=amp;effects[j,4]=gw;subtype='sc_eQTL'
  elif family==5:
   ratio=rng.uniform(.3,3) if bi<40 else 1.
   # Respect absolute beta limits while retaining slope heterogeneity where feasible.
   a=np.clip(amp,.25/min(1,ratio),1.10/max(1,ratio))
   effects[j,:2]=[a,a*ratio];effects[j,4]=np.sign(gw)*rng.uniform(max(.02,max(a,a*ratio)/40),min(.12,min(a,a*ratio)/5)) if min(.12,min(a,a*ratio)/5)>max(.02,max(a,a*ratio)/40) else gw
   ann[j]=float(bi<85);subtype='heterogeneous' if bi<40 else 'aligned'
  else:
   subtype=['global_null','distinct','soma_collision','overlap_collision'][bi//25]
   if bi>=25:
    lo=.4 if bi<50 else .55
    pairs=np.argwhere(np.triu((r*r>=lo)&(r*r<=.85),1))
    if not len(pairs):raise RuntimeError(f'No eligible LD pair in block {bi}')
    j,j2=map(int,pairs[rng.integers(len(pairs))]);r2=float(r[j,j2]**2)
    if bi<50:effects[j,:2]=amp;effects[j2,4]=gw
    elif bi<75:
     effects[j,1]=amp;ann[j]=1;effects[j2,[0,2,4]]=[amp,amp,gw]
    else:
     effects[j,:2]=[amp,amp];ann[j]=1;effects[j2,[0,1,2,4]]=[amp,amp,amp,gw]
  active=np.abs(effects[:,:3]);active=active[active>0]
  for gj in np.flatnonzero(effects[:,4]):
   lo=max(.02,active.max()/40);hi=min(.12,active.min()/5)
   if not lo<=abs(effects[gj,4])<=hi:effects[gj,4]=np.sign(effects[gj,4])*(lo+hi)/2
   gw=effects[gj,4]
  se=1/np.sqrt(2*maf[:,None]*(1-maf[:,None])*n)
  # Exact LD-correlated Gaussian noise through standardized reference genotypes.
  z=r@(effects/se)+g.T@rng.normal(size=(g.shape[0],5))/np.sqrt(g.shape[0]-1)
  beta=z*se;beta[:,3]=np.nan;se[:,3]=np.nan
  np.savez_compressed(OUT/f'locus_{lid:03}.npz',beta=beta,se=se,annotation=ann,splice=splice,n=n,effects=effects,j=j,j2=j2)
  table={'snp':block['ids'],'maf':maf,'annotation':ann}
  for k in [0,1,2,4]:table[f'b{k}']=beta[:,k];table[f's{k}']=se[:,k]
  pd.DataFrame(table).to_csv(OUT/f'locus_{lid:03}.tsv',sep='\t',index=False)
  manifest.append(dict(locus=lid,block=bi,truth=family,subtype=subtype,j=j,j2=j2,r2=r2,n_eqtl=n[2],anchor_source=anchor.source,anchor_row=anchor.row,amp=amp,rho_mol=rho,gw_beta=gw))
pd.DataFrame(manifest).sort_values('locus').to_csv(ROOT/'results/stageA/sim600_manifest.tsv',sep='\t',index=False)
print('600 loci saved')
