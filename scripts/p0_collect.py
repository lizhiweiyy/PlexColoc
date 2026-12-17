from p0_score import D,OBJ,REAL,OUT
from bib_collect import FULL,MARG,PLEX
from pathlib import Path
import pandas as pd,numpy as np,json

def read(p):
    return pd.read_table(p,float_precision='round_trip')
def save(d,name):
    d.to_csv(OUT/name,sep='\t',index=False)
def apoe():
    path=REAL/'APOE'
    assert json.loads((path/'metadata.json').read_text())['effect_allele']=='BIM_A2'
    x=read(path/'regional.tsv')
    base=Path('data/stageB')
    specs=[(0,'ukbppp_cis/APOE','GENPOS','ALLELE1','BETA','SE'),
           (1,'decode_cis/APOE','Pos','effectAllele','Beta','SE'),
           (2,'eqtl_cis/APOE_liver','position','alt','beta','se'),
           (4,'gwas_cis/LDL_C','pos','alt','beta','se')]
    out={}
    for k,file,pos,ea,b,se in specs:
        a=read(base/(file+'.tsv.gz'))
        for rs in ['rs429358','rs7412']:
            row=x[x.rsid==rs].squeeze()
            u=a[a[pos]==(row.pos37 if k==4 else row.pos38)]
            assert len(u)==1
            v=u.iloc[0]
            assert v[ea]==row.bim_a1 and v[b]==-row[f'b{k}'] and v[se]==row[f's{k}']
            if k==4:assert v.rsID==rs and v.ref==row.bim_a2 and v['build']==37
            t=out.setdefault(rs,dict(pos37=int(row.pos37),REF=row.bim_a2,ALT=row.bim_a1,effect=row.bim_a2))
            t[f'Z{k}']=float(row[f'b{k}']/row[f's{k}'])
    return out

def assemble():
    counts=read(D/'counts.tsv')
    counts['N_eff']=4/(1/counts.N_case+1/counts.N_control)
    original=read(OUT/'stageB2_sota_9methods.tsv')
    fin=read(OUT/'aaa_finngen_nonoverlap.tsv')
    vals=[]
    for group,genes in [('real',original.gene.unique()),('finn',fin.gene.unique())]:
        for gene in genes:
            path=(REAL if group=='real' else OBJ/'finn')/gene
            meta=json.loads((path/'metadata.json').read_text())
            trait=meta['trait']
            binary=trait in counts.trait.values
            id0=f'{group}_{gene}.tsv'
            py=read(D/id0)
            p=read((D if binary else OBJ)/'pairwise'/id0)
            dec=p.loc[p.method=='r_mod_decomposition','runtime_sec'].item()
            py.loc[py.method==FULL,'runtime_sec']+=dec
            if binary:
                assert read(path/'regional.tsv').n4.isna().all()
                sota=read(D/'sota'/id0).rename(columns={'PP_focal_any':'PP_Causal'})
                alt=read(D/'total'/id0).iloc[0]
                assert alt.method=='ColocBoost' and alt.id==gene and alt['set']==group
                assert not any("don't contain 'n'" in st for st in [*sota.status,alt.status])
                methods=pd.concat([py,p[p.method!='r_mod_decomposition'],sota],ignore_index=True)
                assert methods.id.dropna().eq(gene).all()
                methods.loc[methods.method=='ColocBoost',['PP_N_total','runtime_N_total','status_N_total','top_snp_N_total','traits_N_total']]=[alt.PP_focal_any,alt.runtime_sec,alt.status,alt.top_snp,alt.coloc_traits]
            else:
                methods=pd.concat([py,original[(original.gene==gene)&~original.method.isin(py.method)]],ignore_index=True)
            methods['gene']=gene
            methods['set']=group
            methods['trait']=trait
            methods['layers']=','.join(map(str,meta['layers']))
            methods['complete']=len(meta['layers'])==4
            methods['n_snps']=meta['n_snps']
            methods['source']=np.where(binary,'fairN_rerun',np.where(methods.method.isin(py.method),'rescore_saved_components','original_quantitative'))
            methods['r_mod_sec']=np.where(methods.method==FULL,dec,np.nan)
            vals.append(methods)
    d=pd.concat(vals,ignore_index=True).drop(columns=['id','PP_replay','replay_abs_delta'])
    d=d.merge(counts,on='trait',how='left',validate='many_to_one')
    d['N_use']=d.method.map({FULL:'SuSiE RSS',MARG:'beta/SE','sign_blind_mvbf':'beta/SE','HyPrColoc':'beta/SE','ColocBoost':'sumstat$n','coloc_abf_raw':'beta/varbeta','coloc_abf_pav_del':'beta/varbeta','coloc_susie_raw':'SuSiE RSS','coloc_susie_pav_del':'SuSiE RSS'})
    d['model_version']=np.where(d.method.isin([FULL,MARG]),'1.1.1','')
    keys=['set','gene','method']
    old=pd.concat([original.assign(set='real'),fin.rename(columns=lambda c:c.removesuffix('_FinnGen')).assign(set='finn')])
    d=d.merge(old[keys+['PP_Causal','runtime_sec','top_snp']],on=keys,how='left',suffixes=('','_original'),validate='one_to_one')
    d['delta']=d.PP_Causal-d.PP_Causal_original
    mask=(d.method==FULL)&d.N_eff.notna()
    d=d.merge(read(D/'bridge.tsv').assign(method=FULL),on=keys,how='left',validate='one_to_one')
    assert d.PP_v111_original_N.notna().equals(mask)
    d['delta_N_only']=d.PP_Causal-d.PP_v111_original_N
    assert len(d)==729 and d.groupby(['set','gene']).method.nunique().eq(9).all()
    assert d.PP_Causal.between(0,1+1e-10).all() and d.runtime_sec.ge(0).all()
    assert d.N_eff.notna().sum()==315 and d.PP_N_total.between(0,1+1e-10).sum()==35
    assert d.status.str.startswith('ok').all() and d.N_use.notna().all()
    d=d.sort_values(keys)
    real=d[d.set=='real']
    finn=d[d.set=='finn'].merge(real[real.trait=='AAA'][['gene','method','PP_Causal']].rename(columns={'PP_Causal':'PP_AAAgen_fairN'}),on=['gene','method'],validate='one_to_one')
    finn['delta_FinnGen_minus_AAAgen']=finn.PP_Causal-finn.PP_AAAgen_fairN
    save(real,'real_70_fairN_benchmark.tsv')
    save(finn,'finngen_11_fairN_benchmark.tsv')
    save(real[['gene','trait','method','source','N_eff','runtime_sec','r_mod_sec','runtime_sec_original','runtime_N_total']],'real_70_runtime_fairN.tsv')
    return d,counts
if __name__=='__main__':
    print(apoe())
    print(assemble()[0].shape)
