from p0_collect import *
import hashlib
from plexcoloc import __version__

def control(suffix):
    x=read(OUT/f'gwas_only_50_check{suffix}.tsv')
    cols=[f'PP_M{i}' for i in range(6)]
    assert len(x)==50 and x.block.is_unique
    np.testing.assert_allclose(x[cols].sum(axis=1),1)
    np.testing.assert_allclose(x[cols[2:]].sum(axis=1),x.PP_Causal)
    return dict(n=len(x),min_z=x.z4.min(),max_z=x.z4.max(),max_PP=x.PP_Causal.max(),
                mean_PP=x.PP_Causal.mean(),mean_class=x[cols].mean().to_dict(),
                **{f'cut_{t:.2f}':dict(FP=int(x.PP_Causal.ge(t).sum()),FPR=x.PP_Causal.ge(t).mean()) for t in (.9,.5)})

def sims():
    d=read(OUT/'stageA_800_p0_benchmark.tsv')
    v=read(D/'sim_replay.tsv')
    assert len(v)==1600 and v.same_peak.all() and v.abs_delta.max()<1e-10
    rows=[]
    for (group,method),h in d.groupby(['set','method']):
        a=h[h.task=='clean_null_and_single']
        c=h[h.task=='collision_localization']
        assert len(h)==(600 if group=='matched' else 200) and h.id.is_unique
        assert h.PP_focal_any.between(0,1+1e-10).all()
        pos=a.truth>=2
        for t in (.5,.8,.9):
            call=a.PP_focal_any>=t
            cc=c.PP_focal_any>=t
            tp=int((pos&call).sum())
            fp=int((~pos&call).sum())
            rows.append(dict(group=group,method=method,threshold=t,positive=int(pos.sum()),negative=int((~pos).sum()),
                TP=tp,FP=fp,power=tp/int(pos.sum()),FPR=fp/int((~pos).sum()),FDR=fp/(tp+fp) if tp+fp else None,
                collisions=len(c),called=int(cc.sum()),j2=int((cc&c.peak.eq(c.j2)).sum()),j1=int((cc&c.peak.eq(c.j)).sum()),
                old_TP=int((pos&a.PP_focal_any_original.ge(t)).sum()),old_FP=int((~pos&a.PP_focal_any_original.ge(t)).sum()),
                old_j2=int((c.PP_focal_any_original.ge(t)&c.peak_original.eq(c.j2)).sum())))
    return rows,dict(n=len(v),same_peak=int(v.same_peak.sum()),max_abs_delta=v.abs_delta.max())

def stats(d):
    rows=[]
    for name,a in [('real',d[d.set=='real']),('binary',d[(d.set=='real')&d.N_eff.notna()]),('finn',d[d.set=='finn'])]:
        for method,h in a.groupby('method'):
            row=dict(group=name,method=method,n=len(h),runtime_median_sec=h.runtime_sec.median(),
                     runtime_sum_sec=h.runtime_sec.sum(),warnings=int(h.status.ne('ok').sum()),
                     instability=int(h.status.str.contains('not stable|did not coverage|not converged|failed|nonconverged',case=False).sum()))
            for t in (.5,.8,.9):
                row[f'calls_{t}']=int(h.PP_Causal.ge(t).sum())
                row[f'old_{t}']=int(h.PP_Causal_original.ge(t).sum()) if h.PP_Causal_original.notna().all() else None
            if h.delta.notna().all():row['max_abs_change']=h.delta.abs().max()
            if method=='ColocBoost' and name!='real':
                row.update(N_total_calls90=int(h.PP_N_total.ge(.9).sum()),max_abs_N_difference=(h.PP_Causal-h.PP_N_total).abs().max(),
                           N_total_discordant90=int((h.PP_Causal.ge(.9)!=h.PP_N_total.ge(.9)).sum()),
                           N_total_warnings=int(h.status_N_total.ne('ok').sum()))
            if method==FULL and name!='real':
                row.update(model_only_calls90=int(h.PP_v111_original_N.ge(.9).sum()),max_abs_N_difference=h.delta_N_only.abs().max())
            rows.append(row)
    return rows

audit=r'''### M0、M1 与 M4
原版路径为 `archive/20261216_p0_singletons/src/plexcoloc/model.py`。第 129–136、242–249、253–268、297 行表明 M1 只有 Olink、SomaScan 或双平台，M0 只有常数和不同 SNP 的双块证据。没有独立的 H1（层 2）或 H2（层 4）。第 197–200、219–241 行按观测坐标边缘化，空块返回 log BF=0。第 133–134、243–248 行对 M4 三个分量直接平均。层 3 缺失而层 2、4 存在时，原 M4 的每位点 BF 为 (2 B₂ B₄ + B₄)/3。第 264–279 行只记录掩码，空块仍进入双块和。

新版 `src/plexcoloc/model.py` 第 242–257 行要求观测到活跃分子层，共享类还要求 GWAS。按剩余分量数平均。此时 M4 为 B₂ B₄，两个调控层都缺失则 M4 权重为零。第 258–265 行加入每个已观测调控层及 GWAS 的单块项，单 SNP 也适用。第 266–286、315–317 行删去任一侧完全空缺的配对并重新归一化。多层块仍在可观测子空间边缘化。仅层 3 缺失时双块数由 20 降至 16。M1 仍表示平台效应。

令 B 为等权尺度平均 BF，a 为注释权重，p=10⁻⁴，q=10⁻⁵。原版 W₀=1+p²D，修复后 W₀=1+p Σ_{k∈{2,3,4}已观测} Σᵢ Bₖᵢ+p²D。D=mean_{(A,B)∈有效配对} Σ_{i≠j} aᵢᴬ BFᵢᴬ aⱼᴮ BFⱼᴮ，空集取零。配对含平台效应 × (eQTL+GWAS 或 GWAS)、单平台 × (另一平台+eQTL+GWAS)、两不同单层。第 94–105 行实现有序异位点和。Wₘ=(m=1 时 p，否则 q) mean_h Σᵢ aᵢₘ BFᵢₕ。PPₘ=Wₘ/ΣW，PP_Causal=Σ_{m=2..5} PPₘ。
`priors.py` 第 9–36 行给出 aᵢₘ=变异数×softmaxᵢ(scoreᵢₘ)，按类均值为一。字典输入的非零分数为 M1 的 1.2 severity+0.6 RSA、M3 的 0.3 severity+SpliceAI+cleavage、M5 的 1.2 max(AlphaMissense,1−SIFT,PolyPhen,severity)。缺失贡献为零。向量输入斜率为 (0,1.2,0,0.3,0,1.2)。

### 协方差、残差与选择
`model.py` 第 14–15、108–136、150–163、201–206、230–241 行。Σ=diag(SE) C diag(SE)，生产 C=I。BF=N(β|0,Σ+U)/N(β|0,Σ)。U=diag(ω) P diag(ω)，非活跃坐标 ω=0，分子尺度取 {0.10,0.40,1.20}，独立 GWAS 尺度取 {0.02,0.08,0.25}，等权笛卡尔积。P 的活跃对角为一，ρ(mol,GWAS)=0。M1 双平台 ρ=±0.75。M2、M3 在 (0,1,2) 上的 (ρ₀₁,ρ₀₂,ρ₁₂) 分别为 (0.85,0.75,0.75)、(0.85,−0.75,−0.75)。M4 取 {2}、{3}、{2,3}，双层 ρ=0.75。M5 双平台 ρ∈{0.80,0.30,−0.50}，第二平台尺度乘 {0.5,1,2}。M0 的另一平台与 eQTL 联合块 ρ=0.75。

`susie_bridge.py` 第 27–49 行调用的包内 R 实现已与 `R/plexcoloc_susie.R` 逐字节核对。R 第 2–20、23–46 行用 R_mod=(1−ŝ)R+ŝI，ŝ 来自 estimate_s_rss。有限 n 下 Aⱼ=√[(n−1)/(zⱼ²+n−2)]，c=√(n−1)，无限近似 Aⱼ=c=1。收敛且可信集数大于一时，z⁽⁻ˡ⁾=A⊙z−R_mod Σ_{h∈CS,h≠l} c(αₕ⊙μₕ)，SE′=SE⊘A。否则返回原 z、SE。桥接器在缺 LD、缺 n 或 n<100 时也回退。第 52–58、93–107、120–127 行及新版 model.py 第 377–407 行枚举各层分量笛卡尔积，取因果质量最大的首个组合的整组六类后验，默认不校正多重性。该分数是选择后的组合统计量。

### 比较方法与样本量
* `scripts/bib_pairwise.R` 第 30–38、48–84 行。coloc.abf 取 maxₖ PP.H4.abf(k,GWAS)，coloc.susie 取 max_{k,l,h} PP.H4.abf(k_l,GWAS_h)。无合格对为零，报错为 NA。真实数据 SuSiE 用 0.99R+0.01I、L=3。PAV-deleted 先删除任一 PAV 及与其 r²≥0.8 的所有 SNP，再对子矩阵重新拟合并同法取最大值。
* `scripts/bib_sota.R` 第 30–49、57–78 行。HyPrColoc 在完整变异交集上，取含 GWAS 和至少一个分子层的簇中最大有限 posterior_prob。ColocBoost 取 focal_outcome 为 GWAS 或 TRUE 且含 GWAS 与其他层的集合中最大有限 cos_npc。top_variable_vcp 只作定位记录。无合格簇为零，平局取首项。两者的分数含义不同。
* `scripts/bib_scores.py` 第 20–38、68–89 行及 `src/plexcoloc/baselines.py` 第 5–6 行。Sign-blind MVBF 的 bₖᵢ=mean_w exp{[z²t/(1+t)−log(1+t)]/2}，t=w²/SE²，w∈{0.02,0.08,0.25,0.4,1.2}。令 Xᵢ=Π_{k≠4} bₖᵢ，Yᵢ=b₄ᵢ。取 (1,pΣX,pΣY,p²Σ_{i≠j} XᵢYⱼ,qΣXᵢYᵢ) 归一化后的末项。PlexColoc marginal 用原 β、SE，full 用上述条件组合。
* 原 `scripts/harmonize_stageB.py` 第 64 行及 `scripts/bib_finngen.py` 第 42–51 行将二分类 n4 留空。`scripts/real_stageB2.R` 第 17–20 行与 pairwise 第 30–33、52–56、98–102 行用正样本量中位数或大样本近似。sota 第 41–49 行查表再查元数据，空缺时省略 n。原 ABF 真实数据未传 N。
* `scripts/p0_fair.R` 第 4–14、16–44 行仅在内存替换 GWAS n4，分子层保持原中位数。full 的 R_mod 分解和两种 coloc.susie 使用 N_eff。ABF 传 N_eff，但 coloc 的 beta/varbeta、cc 路径不使用 N。HyPrColoc 无 n 参数，保留原 binary.outcomes 默认值以隔离 N 的影响。marginal 与 MVBF 也直接使用 β、SE。未按 N 人为缩放效应。
* 本地 `obj/bib_closure/p0/docs.log` 第 1–4、95–101、379–405 行记录包版本、帮助及函数体。ColocBoost 的 sumstat$n 是样本量，内部使用有限 n 的 Z 修正，未指定二分类换算。主分析取 N_eff=4/(1/N_case+1/N_control)，敏感性分析取 N_total=N_case+N_control。两次独立拟合的分数、耗时、状态和首选 SNP 均保留。'''

def table(cols,rows):
    def line(xs):return '| '+' | '.join(map(str,xs))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols)),*(line(x) for x in rows)])

sources={'AAAgen':'https://www.nature.com/articles/s41588-023-01510-y',
         'Mahajan2018_noUKB':'https://academic.oup.com/view-large/163734104',
         'FinnGen R12':'https://storage.googleapis.com/finngen-public-data-r12/summary_stats/finngen_R12_manifest.tsv'}
def provenance():
    checks={}
    for t in ('AAA','T2D','Aortic_Dissection','COPD','IPF'):
        base=Path('data/stageB2/gwas_cis')/t
        z=json.loads(base.with_suffix('.json').read_text())
        item=dict(file=Path(z['source']).name,build=z['build'],header=list(pd.read_table(str(base)+'.tsv.gz',nrows=0)))
        if t=='AAA':
            n=pd.read_table(str(base)+'.tsv.gz',usecols=['N']).N
            item['max_variant_N']=int(n.max())
        checks[t]=item
    checks['AAA_FinnGen']=dict(file='obj/bib_closure/finn_hits.tsv',header=list(read(OBJ/'finn_hits.tsv')))
    return checks

def main():
    d,counts=assemble()
    apo=apoe()
    benchmarks,verify=sims()
    real=stats(d)
    ctrl={'1.1.0':control('_v110'),__version__:control('')}
    assert Path('R/plexcoloc_susie.R').read_bytes()==Path('src/plexcoloc/r/plexcoloc_susie.R').read_bytes()
    checks=provenance()
    tests=(D/'pytest.log').read_text().splitlines()[-1]
    assert 'passed' in tests and 'failed' not in tests
    versions=(D/'docs.log').read_text().splitlines()[:4]
    repro='''模拟复用 Stage A.6 保存的 R_mod 分量，重算两种 PlexColoc 评分，其余七种方法沿用原结果。真实定量性状复用已保存的分解和六种 R 方法，重算三种 Python 方法。二分类主分析和 FinnGen 各自重跑全部九种方法。表内 v1.1 是原方法连接键，实际版本见 model_version。原始表未改动。PP_Causal 是通用分数列，各方法的分数不具有相同的概率解释。真实数据没有真值标签。'''
    design='''scripts/p0_control.py 和 scripts/p0_control.R 使用 RNG 种子 20261216、Stage A 的前 50 个独立编号 EUR 块及其 SE。噪声为 GᵀE/√(n_ref−1)，E 为独立标准正态。分子层无注入信号，层 3 缺失。在随机索引 j 以 R[:,j](目标 Z−原 Zⱼ)/Rⱼⱼ 调整 GWAS，使索引 Z 在 6 至 15 等距分布。两版共用同一批 R_mod 条件分量。'''
    provenance_text=f'''本地 data/stageB2/gwas_cis 的 JSON 标明原文件名。AAA 的逐变异 N 最大为 {checks["AAA"]["max_variant_N"]}，没有分列病例和对照。T2D 切片无 N。FinnGen 切片及 obj/bib_closure/finn_hits.tsv 含病例和对照频率，未列队列人数。病例与对照数依据 [AAAgen 原文]({sources["AAAgen"]})、[去除 UKB 后的 Mahajan 数据表]({sources["Mahajan2018_noUKB"]}) 和 [FinnGen R12 官方清单]({sources["FinnGen R12"]})。清单已保存至 obj/bib_closure/p0/manifest.tsv。使用队列级近似，不能从本地切片独立证实每个 SNP 的实际贡献人数。'''
    runtime='''耗时为秒。full 包含 R_mod 分解及 Python 评分，定量性状沿用原分解计时。R 计时不含读入，方法并发运行。runtime_sec_original 保留历史耗时。状态列保留软件提示，含无可报告簇的正常提示。instability 统计含不稳定、未收敛或失败字样的行。R 分解日志另见 obj/bib_closure/p0/r.log，其中出现 LD 非半正定及矩阵对称化提示。'''
    files=['real_70_fairN_benchmark.tsv','finngen_11_fairN_benchmark.tsv','real_70_runtime_fairN.tsv','gwas_only_50_check.tsv','gwas_only_50_check_v110.tsv','stageA_800_p0_benchmark.tsv']
    paths=[OUT/f for f in files]+[D/'manifest.tsv',D/'sim_replay.tsv',Path('src/plexcoloc/model.py'),Path('src/plexcoloc/priors.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    total_diff=d[d.PP_N_total.notna()&(d.PP_Causal.ge(.9)!=d.PP_N_total.ge(.9))][['set','gene','PP_Causal','PP_N_total']]
    changes=d[d.delta.notna()&(d.PP_Causal.ge(.9)!=d.PP_Causal_original.ge(.9))][['set','method','gene','PP_Causal_original','PP_Causal']]
    issue=d[d.PP_N_total.notna()&d.status.str.contains('not stable|did not coverage|not converged|failed',case=False)]
    summary=dict(version=__version__,pytest=tests,R_packages=versions,control_design=design,negative_control=ctrl,
        sources=sources,local_headers=checks,cohort_scope=provenance_text,cohorts=counts.to_dict('records'),
        scope=repro,runtime=runtime,simulation=benchmarks,replay=verify,real_results=real,
        changed_calls_90=changes.to_dict('records'),ColocBoost_N_discordance_90=total_diff.to_dict('records'),
        ColocBoost_binary_instability=len(issue),APOE=apo,code_audit=audit,sha256=hashes)
    lines=['# PlexColoc P0 计算复核',f'版本 {__version__}。pytest 结果为 {tests}。',repro,'## GWAS 单层阴性对照',design,
      table(['Version','n','FP ≥0.90','FPR ≥0.90','FP ≥0.50','FPR ≥0.50','Max PP','Mean PP'],[
        [k,x['n'],x['cut_0.90']['FP'],x['cut_0.90']['FPR'],x['cut_0.50']['FP'],x['cut_0.50']['FPR'],x['max_PP'],x['mean_PP']] for k,x in ctrl.items()]),
      '各类后验均值如下。逐位点完整结果见 gwas_only_50_check.tsv 和 gwas_only_50_check_v110.tsv。',
      table(['Version',*ctrl[__version__]['mean_class']],[[k,*x['mean_class'].values()] for k,x in ctrl.items()]),
      '## 模拟基准',f'归档模型复算 {verify["n"]} 个分数，峰值一致 {verify["same_peak"]} 个，最大绝对差 {verify["max_abs_delta"]}。阈值为 ≥0.90。碰撞单列，j2 为正确定位。箭头表示原版至新版。',
      table(['LD','Method','Positive','Negative','TP','FP','Power','FPR','FDR','Collision n','j2'],[
      [v['group'],v['method'],v['positive'],v['negative'],f"{v['old_TP']} → {v['TP']}",f"{v['old_FP']} → {v['FP']}",v['power'],v['FPR'],v['FDR'],v['collisions'],f"{v['old_j2']} → {v['j2']}"] for v in benchmarks if v['threshold']==.9 and v['method'] in [PLEX,MARG]]),
      '## 样本量依据',provenance_text,table(counts.columns,counts.values),
      '## 真实位点与复现','real 包含所有主位点，binary 是其中的疾病子集，finn 为复现。原 FinnGen 汇总未列 MVBF。空缺用 — 表示。调用数均按大于等于阈值计算。',
      table(['Set','Method','n','Original ≥0.90','Fair ≥0.90','Fair ≥0.50','Median s','Instability'],[
        [v['group'],v['method'],v['n'],v['old_0.9'] if v['old_0.9'] is not None else '—',v['calls_0.9'],v['calls_0.5'],v['runtime_median_sec'],v['instability']] for v in real]),
      '下表将样本量影响单独列出。full 两列均用新版模型，对照列为原大样本近似。ColocBoost 对照列为 N_total。',
      table(['Set','Method','Reference ≥0.90','N_eff ≥0.90','Max |Δ|'.replace('|','')],[
       [v['group'],v['method'],v.get('model_only_calls90',v.get('N_total_calls90')),v['calls_0.9'],v['max_abs_N_difference']] for v in real if 'max_abs_N_difference' in v]),
      f'二分类 ColocBoost 的 N_eff 运行中有 {len(issue)} 行含不稳定或收敛提示。两种 N 在 0.90 阈值的判定差异共 {len(total_diff)} 个。',
      table(total_diff.columns,total_diff.values),runtime,'## APOE 等位基因',
      'obj/stageB2/loci/APOE/regional.tsv 的效应等位基因为 BIM_A2。scripts/p0_collect.py 对照 data/stageB 中 UKB-PPP、deCODE、肝脏 eQTL 和 GLGC LDL_C 源切片，逐项验证 β 反号且 SE 相同。下列 Z 对应 REF。若按 rs429358 的 C（ε4 标记）或 rs7412 的 T（ε2 标记）报告，所有符号均需反转。单 SNP 不能确定完整单倍型。',
      table(['rsID',*apo['rs7412']],[[rs,*x.values()] for rs,x in apo.items()]),'## 数学和实现审计',audit]
    dest=OUT/'benchmark_closure_summary'
    dest.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    dest.with_suffix('.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':main()
