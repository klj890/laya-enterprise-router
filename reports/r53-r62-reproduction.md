# 第 53–62 轮过程和复现

2026-12-13，Asia/Singapore。参见[研究报告](r53-r62-evidence.md)、[附表](r62-tables.md)、[十轮回顾](r01-r62-review.md)、[推导](mathematical-methods-r53-r62.tex)。对照端点为四类执行，顺序 retrieve/direct/live_tool/clarify。对外先合并中间两类，再在 skip 内分流，沿用 F146。语言面板仅按外层三路计分。没有真实客户数据、正式测试、远程运行或付费 API。

## 按归档复算

在项目根目录并使用已有 .venv。评分程序从原始四类概率复算，不需加载模型。输出为同名派生文件，建议在副本运行。脚本用 NumPy，数据加载与已有项目脚本共享。当前版本和旧证据均需保留。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p="$PWD/.venv/bin/python"
$p scripts/verify_rule_validity.py
$p scripts/verify_dual_laya.py
$p scripts/verify_evidence_cycle.py
$p scripts/r62_coast.py --check
$p scripts/r62_peak.py --check
$p scripts/r61_analysis.py
$p scripts/r61_audit.py
$p scripts/r62_tables.py
$p scripts/verify_evidence_cycle.py
$p -m unittest discover -s tests -p test_evidence_cycle.py
```

[校验清单](evidence/r53-r62-manifest.json)含当期脚本、静态文档、两份计划、测试和证据，不包含会随下一轮更新的 README、进度和总日志。`r61_analysis.py` 计算组内配对、回归与计时。`r61_audit.py` 用独立三路比较逻辑从概率重新统计 44 个确认路径的主终点、各宽度逐项与整题，复核主 p 值、9 组计时分位和 12 个索引诊断模型。`r62_tables.py` 生成附表。正文为人工组织的研究解释，并非由汇总器自动推断。

## 实施日志

1. **10:27–10:31，分区与训练。** 先核查 README、历史结果和 R31–52 摘要，在宿主确认 Torch 2.11.0 MPS 可用。按[预登记](../docs/plans/r53-r62-evidence.md)生成[拟合前哈希](evidence/r62/design.json)。两位独立 AI 作者仅接收旧接口契约和本次规模要求，未接收预测。训练不等候作者完成，不读取新文件。R48 训练缓存按旧元数据 SHA-256 校验，拟合仅限 64 个关联组 3,840 项。校准分组未用于超参搜索。词表和选择器在拟合前锁定，无基于输出的题目筛选。
2. **训练细节。** 128 个系统族的 valid 在单项和八项各衍生一个删段项，共 256。128 个四格族各 4 个原始格加同一条无关档案旁注，共 512。旁注先后由问题行决定，不由正确类别决定。新增项继承原关联组。训练规模 1,152、2,304、4,608，均为 240 步，AdamW、学习率 0.001、衰减 0.01、批 128，每次用完重新打乱，种子 42/17/73。条件链采用 F147 请求等权，线性及 TTT 按项等权。拟合子集标准化，极小标准差用 1 替代，避免常量放大。原 B 保留 R52 旧标准化。Q 首末 30 步平均损失 1.1633→0.4230，L 0.7653→0.0409，QL 0.7016→0.0061，QL+ 0.7661→0.0066。训练损失低仍可能学习词面捷径。CPU 拟合 QL+ 主种子约 0.125 秒，J 和 X 的 TTT 分别为 0.307 和 3.108 秒，前者另含旧头一致性核对。详见[逐步损失和权重摘要](evidence/r62/fit.json)。
3. **10:31–10:35，编制确认面板。** `r53_replay.py` 从 R52 旧预测核对同题单项与八项的转移。`r62_coast.py` 和 `r62_peak.py` 各 80 个全新虚构情景，按 [R41 契约](../docs/plans/r41-author-contract.md)构造。`r54_panel.py` 每个系统族包含 4 档重组共 32 个子项、恢复/假变化/逆序共 24 个、针对有效项 8 个单独对照。每个四格族 6 个视图。每来源 48×64+32×6=3,264 项。不同宽度和视图共享家庭，统计时不合并为新增独立样本。[第二次锁定](evidence/r62/lock.json)包含两来源、拟合文件、执行脚本、计时子集与压缩输入摘要。
4. **盲标。** `r54_blind.py pack` 用种子 5408 打乱 192 个主检验输入，独立 AI 仅见编号、问题和历史。`score` 对齐[返回编码](evidence/r62/second.json)，[分歧](evidence/r62/blind.json)为零。复核者记录编号 37 备用照明每班通电，90 场地延期复用批准，115 原卡退款条件，124 另存结果，160 已部署日志设置这五项需常识推断。主分析一律保留，另算敏感性。作者与读者都是 AI，无法消除共同语言习惯。
5. **10:35–10:38，推理与计时。** 读取新来源和 R46 压力回归，历史 dev 和语言回归使用已校验的本机特征。R52 B 三种子在 dev 和语言面板概率与归档差异检查通过。完整推理 9,934 个去重文本，加载含权重摘要检查 4.251 秒，最短首条 234.41 ms，批 16 合计 88.144 秒，最长 142 tokens，首条与合批余弦约 0.99999994。[推理元数据](evidence/r62/inference.json)。全流程没有截断，未用确认结果选择分类头。拟合 32 个头，另 3 个旧基线和 9 个历史裁剪路径。确认 44×6,528，回归 35×(3,968+108+64)，共 432,132 个概率向量。
6. **真实计时。** 新进程加载读取器 4.725 秒，路径 B、QL+、L 的第一遍首次分别 203.07、50.21、0.66 ms。轮换顺序为 B/QL+/L、QL+/L/B、L/B/QL+，每轮打乱相同的 64 题。每路径每遍先 5 次，后 64 次，共 45 个首次与预热，576 条热请求。包括真实 plan_request、段落匹配或分词编码、判断和合并，MPS 路径显式同步。无 HTTP、排队、检索、工具执行或生成。每组结束时采样，MPS 当前分配最大读数约 1.20 GiB，驱动分配 2.65 GiB，并非连续显存峰值。共享进程 RSS 高水位约 2.77 GiB。F155 取最近秩，三遍最坏判预警。同机模型驻留，无跨请求特征缓存。
7. **10:38–10:40，统计和补充验证。** 主分析出表后观察到近词旁注异常，记录[事后检验](../docs/plans/r61-index-audit.md)。`r61_index.py --infer` 在 96 个家族各 6 个视图上实算 12 条路径，另 6,912 个概率向量，冻结新旧头不动。第一次完成推理后，写脚本摘要时传入字符串导致报错。改用路径后全量重跑，前后概率包的 SHA-256 同为 `fb887a18e596114c22b81d96570b2106ed508ce35690ffd1c98ebc992034b3a8`。重跑 1,248 个唯一文本，编码 13.90 秒。[新轨迹](evidence/r62/index-meta.json)与原确认重复条件的 12 组主双侧及两种旁注直接处理计数差均为零。
8. **复核与回顾。** [审计结果](evidence/r62/audit.json)包含原始计数和索引误跳分来源重算。新增 7 项不变量测试。`verify_research_development.py` 发现 549 项，排除 27 项直接触及保留分区的测试，522 项通过，受保护文件拦截日志为空。[测试记录](evidence/r62/checks.json)。没有修改运行时、API、依赖版本、默认路由或正式验收状态。

## 从头重跑的条件

重训需要本机 run-3、R47 工作区已校验 B-train/B-dev/B-lang 特征和旧 B 条件链及 TTT 权重，重建方法参见[上周期记录](r47-r52-reproduction.md)。新模型缓存存于 `checkpoints/r62`，未打包模型权重。请在独立副本重跑拟合和计时，因计时及 fit.json 会改变，须重新生成工作副本的推理锁，不能覆盖原证据。归档复算不依赖该缓存。隔离目录 `checkpoints/r47/lib` 提供 Laya 0.6.0、vegaml 0.20.8，项目 .venv 仍为 Laya 0.3.21。

```sh
export RUN3="$PWD/checkpoints/run-3"
export PYTHONPATH="$PWD/checkpoints/r47/lib:$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p checkpoints/r62
(cd checkpoints/r62 && "$p" ../../scripts/r57_fit.py)
"$p" scripts/r54_panel.py
(cd checkpoints/r62 && "$p" ../../scripts/r59_predict.py)
(cd checkpoints/r62 && "$p" ../../scripts/r60_time.py)
"$p" scripts/r61_analysis.py
(cd checkpoints/r62 && "$p" ../../scripts/r61_index.py --infer)
"$p" scripts/r61_audit.py
"$p" scripts/r62_tables.py
```

公式对照为 F157–158 选段及命中，F159 特征复制的参数化，F160 训练衍生项，F161 PCA，F162–163 同题两侧与抽样，F164 得失分解，F165 非独立任务界。另沿用 [F146–148、F152–155](mathematical-methods-r47-r52.tex) 进行动作合并、损失、修复上界、精确检验、校准误差和时延统计。
