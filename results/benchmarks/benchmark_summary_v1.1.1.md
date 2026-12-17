# PlexColoc P0 计算复核

版本 1.1.1。pytest 结果为 70 passed in 44.13s。

模拟复用 Stage A.6 保存的 R_mod 分量，重算两种 PlexColoc 评分，其余七种方法沿用原结果。真实定量性状复用已保存的分解和六种 R 方法，重算三种 Python 方法。二分类主分析和 FinnGen 各自重跑全部九种方法。表内 v1.1 是原方法连接键，实际版本见 model_version。原始表未改动。PP_Causal 是通用分数列，各方法的分数不具有相同的概率解释。真实数据没有真值标签。

## GWAS 单层阴性对照

scripts/p0_control.py 和 scripts/p0_control.R 使用 RNG 种子 20261216、Stage A 的前 50 个独立编号 EUR 块及其 SE。噪声为 GᵀE/√(n_ref−1)，E 为独立标准正态。分子层无注入信号，层 3 缺失。在随机索引 j 以 R[:,j](目标 Z−原 Zⱼ)/Rⱼⱼ 调整 GWAS，使索引 Z 在 6 至 15 等距分布。两版共用同一批 R_mod 条件分量。

| Version | n | FP ≥0.90 | FPR ≥0.90 | FP ≥0.50 | FPR ≥0.50 | Max PP | Mean PP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1.0 | 50 | 46 | 0.92 | 50 | 1.0 | 0.9826367648247438 | 0.9291231449956832 |
| 1.1.1 | 50 | 0 | 0.0 | 0 | 0.0 | 0.39901116742299 | 0.08250628004015353 |

各类后验均值如下。逐位点完整结果见 gwas_only_50_check.tsv 和 gwas_only_50_check_v110.tsv。

| Version | PP_M0 | PP_M1 | PP_M2 | PP_M3 | PP_M4 | PP_M5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1.0 | 0.07087310409093987 | 3.750913376972285e-06 | 0.0658078762578696 | 0.06210941756541022 | 0.7444938801975239 | 0.05671197097487945 |
| 1.1.1 | 0.9174932116924982 | 5.082673481146192e-07 | 0.009573953622963536 | 0.008414000163427467 | 0.0570396013061523 | 0.007478724947610245 |

## 模拟基准

归档模型复算 1600 个分数，峰值一致 1600 个，最大绝对差 4.085620730620576e-14。阈值为 ≥0.90。碰撞单列，j2 为正确定位。箭头表示原版至新版。

| LD | Method | Positive | Negative | TP | FP | Power | FPR | FDR | Collision n | j2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matched | PlexColoc_marginal | 400 | 150 | 311 → 296 | 5 → 4 | 0.74 | 0.02666666666666667 | 0.013333333333333334 | 50 | 4 → 4 |
| matched | PlexColoc_v1.1_r_mod | 400 | 150 | 310 → 295 | 5 → 4 | 0.7375 | 0.02666666666666667 | 0.013377926421404682 | 50 | 19 → 19 |
| stress | PlexColoc_marginal | 133 | 50 | 101 → 95 | 2 → 2 | 0.7142857142857143 | 0.04 | 0.020618556701030927 | 17 | 3 → 3 |
| stress | PlexColoc_v1.1_r_mod | 133 | 50 | 102 → 97 | 3 → 3 | 0.7293233082706767 | 0.06 | 0.03 | 17 | 7 → 7 |

## 样本量依据

本地 data/stageB2/gwas_cis 的 JSON 标明原文件名。AAA 的逐变异 N 最大为 1123800，没有分列病例和对照。T2D 切片无 N。FinnGen 切片及 obj/bib_closure/finn_hits.tsv 含病例和对照频率，未列队列人数。病例与对照数依据 [AAAgen 原文](https://www.nature.com/articles/s41588-023-01510-y)、[去除 UKB 后的 Mahajan 数据表](https://academic.oup.com/view-large/163734104) 和 [FinnGen R12 官方清单](https://storage.googleapis.com/finngen-public-data-r12/summary_stats/finngen_R12_manifest.tsv)。清单已保存至 obj/bib_closure/p0/manifest.tsv。使用队列级近似，不能从本地切片独立证实每个 SNP 的实际贡献人数。

| trait | endpoint | N_case | N_control | N_total | N_eff |
| --- | --- | --- | --- | --- | --- |
| COPD | J10_COPD | 24138 | 409070 | 433208 | 91172.20051337926 |
| IPF | IPF | 2700 | 494583 | 497283 | 10741.361357617292 |
| Aortic_Dissection | I9_AORTDIS | 1150 | 463106 | 464256 | 4588.605424593327 |
| AAA_FinnGen | I9_ABAORTANEUR | 4439 | 463106 | 467545 | 17587.419683666812 |
| AAA | AAAgen | 39221 | 1086107 | 1125328 | 151416.12986435954 |
| T2D | Mahajan2018_noUKB | 55005 | 400308 | 455313 | 193440.04269590368 |

## 真实位点与复现

real 包含所有主位点，binary 是其中的疾病子集，finn 为复现。原 FinnGen 汇总未列 MVBF。空缺用 — 表示。调用数均按大于等于阈值计算。

| Set | Method | n | Original ≥0.90 | Fair ≥0.90 | Fair ≥0.50 | Median s | Instability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| real | ColocBoost | 70 | 15 | 21 | 22 | 54.0235 | 51 |
| real | HyPrColoc | 70 | 12 | 12 | 20 | 0.8570000000000075 | 0 |
| real | PlexColoc_marginal | 70 | 17 | 16 | 19 | 0.12024363875389099 | 0 |
| real | PlexColoc_v1.1_full | 70 | 25 | 24 | 30 | 32.303628530815246 | 0 |
| real | coloc_abf_pav_del | 70 | 17 | 17 | 21 | 0.0825000000000955 | 0 |
| real | coloc_abf_raw | 70 | 21 | 21 | 24 | 0.11650000000001601 | 0 |
| real | coloc_susie_pav_del | 70 | 21 | 21 | 24 | 10.37649999999995 | 0 |
| real | coloc_susie_raw | 70 | 21 | 21 | 26 | 11.70949999999995 | 0 |
| real | sign_blind_mvbf | 70 | 19 | 19 | 21 | 0.008221326395869255 | 0 |
| binary | ColocBoost | 24 | 0 | 6 | 7 | 26.3715 | 14 |
| binary | HyPrColoc | 24 | 3 | 3 | 7 | 0.1049999999999965 | 0 |
| binary | PlexColoc_marginal | 24 | 4 | 4 | 5 | 0.10772779583930969 | 0 |
| binary | PlexColoc_v1.1_full | 24 | 7 | 7 | 11 | 23.988849683672193 | 0 |
| binary | coloc_abf_pav_del | 24 | 4 | 4 | 5 | 0.07049999999999909 | 0 |
| binary | coloc_abf_raw | 24 | 6 | 6 | 7 | 0.0949999999999989 | 0 |
| binary | coloc_susie_pav_del | 24 | 7 | 7 | 9 | 6.684999999999995 | 0 |
| binary | coloc_susie_raw | 24 | 7 | 7 | 10 | 9.102000000000004 | 0 |
| binary | sign_blind_mvbf | 24 | 6 | 6 | 7 | 0.0075728315860033035 | 0 |
| finn | ColocBoost | 11 | 0 | 1 | 1 | 8.05199999999999 | 3 |
| finn | HyPrColoc | 11 | 1 | 1 | 2 | 0.169000000000011 | 0 |
| finn | PlexColoc_marginal | 11 | 1 | 1 | 1 | 0.056582242250442505 | 0 |
| finn | PlexColoc_v1.1_full | 11 | 2 | 2 | 5 | 20.806845517724753 | 0 |
| finn | coloc_abf_pav_del | 11 | 2 | 2 | 2 | 0.0919999999999987 | 0 |
| finn | coloc_abf_raw | 11 | 2 | 2 | 2 | 0.0720000000000027 | 0 |
| finn | coloc_susie_pav_del | 11 | 1 | 1 | 1 | 6.459 | 0 |
| finn | coloc_susie_raw | 11 | 2 | 2 | 2 | 7.339 | 0 |
| finn | sign_blind_mvbf | 11 | — | 2 | 2 | 0.005666445940732956 | 0 |

下表将样本量影响单独列出。full 两列均用新版模型，对照列为原大样本近似。ColocBoost 对照列为 N_total。

| Set | Method | Reference ≥0.90 | N_eff ≥0.90 | Max Δ |
| --- | --- | --- | --- | --- |
| binary | ColocBoost | 5 | 6 | 1.0 |
| binary | PlexColoc_v1.1_full | 7 | 7 | 5.300086287629568e-07 |
| finn | ColocBoost | 1 | 1 | 0.1744 |
| finn | PlexColoc_v1.1_full | 2 | 2 | 0.0 |

二分类 ColocBoost 的 N_eff 运行中有 17 行含不稳定或收敛提示。两种 N 在 0.90 阈值的判定差异共 1 个。

| set | gene | PP_Causal | PP_N_total |
| --- | --- | --- | --- |
| real | ECM1 | 1.0 | 0.0 |

耗时为秒。full 包含 R_mod 分解及 Python 评分，定量性状沿用原分解计时。R 计时不含读入，方法并发运行。runtime_sec_original 保留历史耗时。状态列保留软件提示，含无可报告簇的正常提示。instability 统计含不稳定、未收敛或失败字样的行。R 分解日志另见 obj/bib_closure/p0/r.log，其中出现 LD 非半正定及矩阵对称化提示。

## APOE 等位基因

obj/stageB2/loci/APOE/regional.tsv 的效应等位基因为 BIM_A2。scripts/p0_collect.py 对照 data/stageB 中 UKB-PPP、deCODE、肝脏 eQTL 和 GLGC LDL_C 源切片，逐项验证 β 反号且 SE 相同。下列 Z 对应 REF。若按 rs429358 的 C（ε4 标记）或 rs7412 的 T（ε2 标记）报告，所有符号均需反转。单 SNP 不能确定完整单倍型。

| rsID | pos37 | REF | ALT | effect | Z0 | Z1 | Z2 | Z4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rs429358 | 45411941 | T | C | T | 97.57788469882655 | 20.419759875355144 | 0.27456023478151276 | -113.75301465586543 |
| rs7412 | 45412079 | C | T | C | -54.05436786113409 | 11.916412411490414 | -0.5912277591542032 | 196.7732336334503 |

## 数学和实现审计

### M0、M1 与 M4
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
* 本地 `obj/bib_closure/p0/docs.log` 第 1–4、95–101、379–405 行记录包版本、帮助及函数体。ColocBoost 的 sumstat$n 是样本量，内部使用有限 n 的 Z 修正，未指定二分类换算。主分析取 N_eff=4/(1/N_case+1/N_control)，敏感性分析取 N_total=N_case+N_control。两次独立拟合的分数、耗时、状态和首选 SNP 均保留。
