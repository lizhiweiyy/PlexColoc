from pathlib import Path
import json,re
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/stageA'
df=pd.read_csv(OUT/'sim600_predictions.tsv.gz',sep='\t')
def metrics(y,s):
 y=np.asarray(y,bool);s=np.asarray(s,float);n1=y.sum();n0=(~y).sum()
 auc=(rankdata(s)[y].sum()-n1*(n1+1)/2)/(n1*n0) if n1*n0 else np.nan
 order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order];tp=np.cumsum(ys);fp=np.cumsum(~ys);end=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
 recall=tp[end]/n1 if n1 else np.full(len(end),np.nan);precision=tp[end]/(tp[end]+fp[end]);ap=np.sum(np.diff(np.r_[0,recall])*precision)
 return float(auc),float(ap)
curves=[];summaries=[]
for method,g in df.groupby('method'):
 for task in ['causal','coding_rescue','shedding_reversal','artifact_suppression']:
  if task=='causal':h=g;y=h.truth>=2;s=h.PP_Causal;definition='M2-M5 vs M0-M1'
  elif task=='coding_rescue':h=g[g.truth.isin([0,1,5])];y=h.truth==5;s=h.PP_Causal;definition='M5 vs M0-M1; other causal families excluded'
  elif task=='shedding_reversal':h=g;y=h.truth==3;s=h.PP_M3;definition='M3 vs all other classes; unavailable for sign-blind methods'
  else:h=g[g.truth!=0];y=h.truth==1;s=1-h.PP_Causal;definition='reject M1 vs retain M2-M5; global/distinct null excluded'
  valid=s.notna();h=h[valid];y=np.asarray(y[valid]);s=np.asarray(s[valid]);auc,ap=metrics(y,s) if len(s) else (np.nan,np.nan)
  for t in np.linspace(0,1,101):
   pred=s>=t;tp=int(np.sum(y&pred));fp=int(np.sum(~y&pred));fn=int(np.sum(y&~pred));tn=int(np.sum(~y&~pred));precision=tp/(tp+fp) if tp+fp else np.nan;recall=tp/(tp+fn) if tp+fn else np.nan;fdr=(fp/(tp+fp) if tp+fp else 0.) if len(s) else np.nan
   row=dict(method=method,task=task,threshold=round(t,2),n=len(s),TP=tp,FP=fp,TN=tn,FN=fn,Power=recall,Empirical_FDR=fdr,Precision=precision,Recall=recall,AUROC=auc,AUPRC=ap,definition=definition)
   curves.append(row)
   if np.isclose(t,.5) or np.isclose(t,.9):summaries.append(row)
pd.DataFrame(curves).to_csv(OUT/'sim600_power_fdr_curves.tsv',sep='\t',index=False)
pd.DataFrame(summaries).to_csv(OUT/'sim600_ablation_summary.tsv',sep='\t',index=False)
conf=[]
for method in ['PlexColoc_full','PlexColoc_marginal']:
 g=df[df.method==method];pred=np.argmax(g[[f'PP_M{i}' for i in range(6)]].values,axis=1)
 for i in range(6):
  for j in range(6):conf.append(dict(method=method,truth=i,predicted=j,count=int(np.sum((g.truth==i)&(pred==j)))))
pd.DataFrame(conf).to_csv(OUT/'sim600_confusion_matrix.tsv',sep='\t',index=False)
collision=[]
for method in ['PlexColoc_full','PlexColoc_marginal','PlexColoc_ablation_no_distinct','coloc_susie_raw','coloc_abf_raw','sign_blind_mvbf']:
 for lo,hi in [(.4,.6),(.6,.75),(.75,.9)]:
  g=df[(df.method==method)&(df.r2>=lo)&(df.r2<hi)]
  for threshold in [.5,.9]:
   collision.append(dict(method=method,r2_bin=f'{lo:.2f}-{hi:.2f}',n=len(g),threshold=threshold,any_causal_detection_rate=float((g.PP_Causal>=threshold).mean()),strict_truth_false_causal_rate=float((g.PP_Causal>=threshold).mean()),M2_selected_rate=float((g[[f'PP_M{k}' for k in range(6)]].values.argmax(1)==2).mean()) if g.PP_M2.notna().all() else np.nan,false_M3_rate=float((g.PP_M3>=threshold).mean()) if g.PP_M3.notna().all() else np.nan))
pd.DataFrame(collision).to_csv(OUT/'sim600_ld_collision_by_r2.tsv',sep='\t',index=False)
summary=pd.DataFrame(summaries);core=summary[(summary.task=='causal')&(summary.threshold==.9)].copy()
full=core[core.method=='PlexColoc_full'].iloc[0];margins=[]
for _,row in core.iterrows():margins.append(dict(against=row.method,delta_power=float(full.Power-row.Power),delta_FDR=float(full.Empirical_FDR-row.Empirical_FDR),delta_AUROC=float(full.AUROC-row.AUROC),delta_AUPRC=float(full.AUPRC-row.AUPRC)))
# Secondary endpoint explicitly acknowledges causal constituents within collision traps.
sensitivity=[]
for method,g in df.groupby('method'):
 y=(g.truth>=2)|g.subtype.isin(['soma_collision','overlap_collision']);auc,ap=metrics(y,g.PP_Causal)
 sensitivity.append(dict(method=method,AUROC=auc,AUPRC=ap,truth_definition='any simulated causal constituent including collision traps'))
pd.DataFrame(sensitivity).to_csv(OUT/'sim600_truth_sensitivity.tsv',sep='\t',index=False)
text=(OUT/'tests_stageA5.log').read_text();match=re.search(r'(\d+) passed',text)
sc=pd.read_csv(OUT/'scalability_runtime_memory.tsv',sep='\t');missing=pd.read_csv(OUT/'stress_missing_layers.tsv',sep='\t');overlap=pd.read_csv(OUT/'stress_sample_overlap.tsv',sep='\t')
statuses=pd.concat([pd.read_csv(p,sep='\t') for p in (ROOT/'obj/stageA/r_components').glob('*_status.tsv')],ignore_index=True)
statuses.to_csv(OUT/'susie_diagnostics.tsv',sep='\t',index=False)
audit=dict(version='1.0.0',stage='A.5',computation_complete=True,scientific_acceptance=False,simulation_loci=int(df.locus.nunique()),methods=int(df.method.nunique()),prediction_rows=len(df),missing_layer_loci=len(missing),overlap_unique_loci=int(overlap.locus.nunique()),scalability_rows=len(sc),unit_tests=int(match[1]) if match else None,tests_passed=bool(match) and 'failed' not in text,install_mode='PYTHONPATH=src; editable wheel built; external environment read-only; regular wheel successfully installed into project-local target',network_downloads=0,real_R_versions={'coloc':'5.2.3','susieR':'0.14.2','data.table':'1.18.4'},susie_fits=len(statuses),susie_nonconverged=int((~statuses.converged.astype(bool)).sum()),causal_threshold_0_9=core.replace({np.nan:None}).to_dict('records'),full_minus_competitor_margins=margins,missing_mean_entropy_delta=float(missing.entropy_delta.mean()),overlap_false_causal=overlap.groupby(['rho_null','null_type','method']).false_causal_0_9.mean().reset_index().to_dict('records'),scalability_success=bool((sc.status=='ok').all()),limitations=[
'Full selects the maximum-causal conditional pair; this is not a calibrated locus union posterior. Strict FDR <=5% is not guaranteed.',
'Overlap stress distinct policies: '+', '.join(sorted(overlap.distinct_policy.unique()))+'. Production requires C = I.',
'Collision family is labelled M0 per benchmark specification despite causal constituents; alternative truth sensitivity is supplied.',
'Physical separation of LD windows does not prove statistical independence; repeated block use requires block-aware uncertainty estimates.',
'Annotations are simulated scenario annotations; Excel anchors constrain amplitude/frequency only, not verified variant-level function.',
'No external target validation or therapeutic causal claim is made.',
'Scalability uses one replicate and block-diagonal repetitions of real LD; GNU time peak is maximum process RSS, not simultaneous process-tree sum.',
'Coloc max over molecular pairs and SuSiE pairs is a ranking score, not a calibrated locus union posterior.',
'SuSiE nonconvergence is retried with 1000 iterations; remaining raw-layer failures use marginal summaries for PlexColoc. Deleted-fit warnings/errors remain in R logs and status.',
'Variant prior coefficients and class prior probabilities are fixed; no held-out empirical calibration is claimed.'
])
json.dump(audit,open(OUT/'stageA_metrics.json','w'),indent=2,allow_nan=False)
lines=['# Stage A 技术审计','','本轮 A.5 仅重新汇总已有组件；下文安装、压力测试、扩展性与 bootstrap 记录均来自 Stage A v1，未在修复后重新验证。A.5 本轮结论见末尾修复审计及聚合规则比较表。','',f"已完成 600 位点 × {audit['methods']} 方法，共 {len(df):,} 行预测；真实 R 调用已完成。{audit['unit_tests']} 项单元测试通过。",'',
'安装：可编辑 wheel 构建成功；指定环境不可写，实际使用 `PYTHONPATH=src`。常规 wheel 已成功安装到项目内独立目录，并验证版本与 R 桥接资源。全程零下载，未生成投稿正文或最终图。','',
'## 因果目标识别（阈值 0.90）','', '| Method | Power | Empirical FDR | AUROC | AUPRC |','|---|---:|---:|---:|---:|']
for _,r in core.iterrows():lines.append(f'| {r.method} | {r.Power:.4f} | {r.Empirical_FDR:.4f} | {r.AUROC:.4f} | {r.AUPRC:.4f} |')
lines+=['','胜负差值逐项见 `stageA_metrics.json`；未预设 PlexColoc 胜出。机制概率不适用于 sign-blind 竞争方法，对应 PP_M0–PP_M5 保留 NA。', '',
'## 完成范围与解释边界','',
'100 个真实 EUR LD 窗口覆盖 22 条常染色体，每窗 350 SNP，MAC≥5。600 核心模拟、120 缺失层位点、400 重叠压力位点（两种 C 各评估一次）和 23 项单线程扩展性运行均已保存。', '',
'分子/疾病误差协方差在核心模拟中为 I（非重叠队列）；重叠压力测试使用独立模拟的 12,000 个全基因组 null SNP 估计，严格执行 ≥2,000 个 |z|<2 SNP 门槛。','',
'SuSiE 条件化使用有限样本 PVE 校正 z、sqrt(N−1) 系数尺度及相应 SE 转换，所有层的组件组合单独保留。全模型选取因果概率最高的组件并报告其完整六分类后验；这是选择后的组件摘要，不构成多信号 union 后验的校准证明。','',
'编码救回指标定义为 M5 对 M0/M1，排除其它真实因果机制；逆向 shedding 指标使用 PP_M3；artifact suppression 用 1−PP_Causal 对比 M1 与 M2–M5。AUROC 使用平均秩，AUPRC 为按并列分数组计算的 average precision。','',
'缺失层不保证每个位点熵都增大；报告实际熵差和 Brier 分数。跨块 C≠0 时 distinct 乘积仅为显式近似，因此本轮不能宣称已实现完整精确重叠校准。', '',
'碰撞情景含真实因果分量，按要求归 M0 的假阳性指标不等同于“任何因果分量”任务；额外提供 `sim600_truth_sensitivity.tsv` 防止错误解读。','',
'扩展性结果为单次运行，包含进程启动/I/O 的 wall time 与内部 compute time 分列。大 p 使用真实 LD 块对角重复，尚不能代表任意稠密跨块 LD；峰值内存是 GNU time 的最大进程 RSS。','',
'以上限制意味着本轮数据是可复现的工程与方法审计，尚不足以宣称所有 v1.0 科学验收条件通过。具体失败或性能弱点以实际表格为准。']
full_row=core[core.method=='PlexColoc_full'].iloc[0];marginal_row=core[core.method=='PlexColoc_marginal'].iloc[0];abf_row=core[core.method=='coloc_abf_raw'].iloc[0]
lines+=['','## 本轮观察到的性能边界','',
 f"阈值 0.90：full 相对真实 coloc.abf_raw 的 power 差为 {(full_row.Power-abf_row.Power)*100:+.2f} 个百分点，FDR 差为 {(full_row.Empirical_FDR-abf_row.Empirical_FDR)*100:+.2f} 个百分点；相对 marginal 的 power 差为 {(full_row.Power-marginal_row.Power)*100:+.2f} 个百分点。因此不能把 SuSiE 汇总视为已证明全面优于边际模型。",'',
 f"原始层 SuSiE 拟合共 {len(statuses)} 次，统一重试后仍有 {audit['susie_nonconverged']} 次未收敛；PlexColoc 对该层使用边际回退，竞争结果保留收敛标记。",'',
 'full 的六分类 argmax 召回率依 M0–M5 顺序为：'+', '.join(f"{next(x['count'] for x in conf if x['method']=='PlexColoc_full' and x['truth']==k and x['predicted']==k)}%" for k in range(6))+'。编码目标的机制分类与因果目标救回是不同指标，不能互相替代。','',
 '缺失 Soma / eQTL 后的平均熵变化分别为 '+', '.join(f"{missing[missing.dropped_layer==layer].entropy_delta.mean():+.4f}" for layer in ['Soma','eQTL'])+' nats；这是实际平均变化，不代表每个位点都变得更不确定。','',
 '跨块 C≠0 的压力测试结果仅支持当前显式近似的经验表现；独立的 pruned rank-two 接口尚未替代六分类模型的全部一般协方差 distinct 分量。', '',
 'M2/M3 的 0.80–0.95 相关参数作用于联合 log-amplitude 扰动；边界截断后的跨位点经验效应相关不等同于这个生成参数。', '',
 '按 100 个 LD 块、每块保留六种场景进行 500 次 bootstrap 的区间见 sim600_block_bootstrap.tsv。']
(OUT/'stageA_summary.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:audit[k] for k in ['prediction_rows','unit_tests','tests_passed','susie_nonconverged','scalability_success']},indent=2))

comparison=pd.read_csv(OUT/'stageA5_aggregator_comparison.tsv',sep='\t')
audit['aggregation']='best_causal_pair'
audit['stageA5_comparison']=comparison.replace({np.nan:None}).to_dict('records')
audit['strict_FDR_le_0_05_at_0_9']=bool(full.Empirical_FDR<=.05)
audit['selection_scope']='Same Stage A benchmark used for comparison; no held-out calibration claimed.'
audit['stale_v1_outputs']=['sim600_block_bootstrap.tsv','stress_missing_layers.tsv','stress_sample_overlap.tsv','scalability_runtime_memory.tsv','validation.json','wheel_tests.log']
json.dump(audit,open(OUT/'stageA_metrics.json','w'),indent=2,allow_nan=False)
with open(OUT/'stageA_summary.md','a') as f:
 f.write('\n## Stage A.5 修复及分解审计\n\n采用 best_causal_pair，保留完整组件后验，另报 union 独立近似及上下界。没有重模拟或重跑 R 拟合。证据权重来自不同条件化残差，不能解释为共同数据上的贝叶斯模型平均；noisy-OR 不具独立性校准保证。先验除以 K 不是 FDR 保证。\n\n')
 for _,row in comparison.query("rule=='best_causal_pair' and threshold==0.9").iterrows():
  f.write(f"- {row.task}: n={row.n}, power={row.Power:.4f}, FPR={row.Empirical_FPR:.4f}, FDR={row.Empirical_FDR:.4f}\n")
 f.write('\n严格 600 位点 FDR≤5% 验收未通过；不能把碰撞检出增加隐藏成改善的严格 FDR。碰撞 M2 组件分类率见比较表，检出任何因果信号本身不证明定位到 j2。六分类结果不证明干预方向准确。旧 bootstrap、压力测试、扩展性和 wheel 验证仍为 v1 归档语义，未宣称已重算。\n')

localization=pd.read_csv(OUT/'stageA5_collision_localization.tsv',sep='\t')
audit['collision_localization_audit']={'collision_loci':len(localization),'called_causal_ge_0_9':int((localization.PP_Causal>=.9).sum()),'called_M2_ge_0_9':int(localization.called_M2_0_9.sum()),'called_causal_and_all_four_alpha_prefer_j2':int(((localization.PP_Causal>=.9)&localization.all_four_components_prefer_j2).sum())}
json.dump(audit,open(OUT/'stageA_metrics.json','w'),indent=2,allow_nan=False)
