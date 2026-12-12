# 候选条件化路由器多方案训练与对比实验矩阵

日期：2026-09-29
状态（2026-11-29）：公开开发集 4B/9B 配对逐题最优为 81/120，低于 96/120，39 条双失败待人工复核。新合成开发面板已冻结 240 条训练、60 条验证请求，草案矩阵实测 0/1,200。正式候选路由训练、校准、独立盲测和经济效果验收仍待准入。[公开配对实测](../../reports/paired-screen-next-v1-9b-quality-results-2026-09-30.md) · [新合成面板](../../reports/validation-implementation-2026-11-29.md#候选-llm-新合成开发面板)

## 1. 目标

本计划允许尝试多种架构、候选表示、损失和训练参数，但将“炼丹”约束为可复现、可停止、可比较的实验过程。

目标不是在 validation 上寻找一个最高 route accuracy，而是回答：

1. 请求信息和模型信息联合建模是否优于固定路线和五档难度；
2. 路由器是否学到了可迁移的能力匹配，而不是记住模型名称；
3. 在质量、风险和 SLA 约束下，是否能稳定降低完整请求成本；
4. 复杂模型带来的收益是否超过训练、推理和维护成本；
5. 新模型或价格变化时，哪些表示和策略最稳定。

## 2. 先冻结再搜索

在首个正式训练任务前冻结：

- 请求、候选配置和 outcome schema；
- train/validation/calibration-fit/calibration-cert/shadow-test 分区哈希；
- 候选 catalog、能力画像、rubric、价格和策略版本；
- 主 operating point 和硬约束；
- 训练任务数、总设备小时和单任务时限；
- 失败是否计入预算及可重跑条件；
- 主要比较、探索性比较和统计方法；
- checkpoint 选择指标和并列规则。

目标候选矩阵尚未准备好时，可以完成代码、配置和公开矩阵 smoke，但不能提前声称某一方案适合目标业务。

### 2.1 已采纳的本地候选方向

原混合 API 目录保留在 `data/candidate-router-v1/catalog.json`，但已停止执行。新的机器可读目录位于
`data/candidate-router-v1/catalog-local-v1.json`，完整方案见
`docs/plans/2026-09-29-local-open-model-outcome-plan.md`。当前目录版本为
`candidate-local-catalog-v1-draft-20260929`，不等于模型已经下载、执行或产生训练标签。

每个“模型 + reasoning effort”是独立候选配置：

| ID | 候选配置 | 首轮范围 | 作用 |
|---|---|---:|---|
| L0 | `Qwen/Qwen3.5-4B`，BF16，non-thinking | 300 | 小模型速度基线 |
| L1 | `Qwen/Qwen3.5-9B`，BF16，non-thinking | 300 | 平衡配置 |
| L2 | `Qwen/Qwen3.5-9B`，BF16，thinking | 300 | 同权重思考模式对照 |
| L3 | `google/gemma-3-12b-it`，BF16 | 300 | 跨模型家族候选 |

首轮目标为 train 240 条、validation 60 条。必须先完成 answerability/fixture/rubric 审核，再按 connected group、来源、语言和任务族确定性采样。四个候选覆盖同一批请求，初始每格运行一次，计划产生 1,200 个 outcome 槽位。增加重复次数须另行冻结方差切片和预算。

合成开发面板已按 240/60 冻结，并通过可回答性、场景家族隔离和严格评分规则检查。正式方案的公开可执行、企业材料和澄清配额，以及候选结果、最终配置和执行预算仍待验收。[合成开发记录](../../reports/validation-implementation-2026-11-29.md#候选-llm-新合成开发面板)

calibration-fit、calibration-cert、shadow-test 和 external-test 均禁止进入首轮目录采样。API 返回的实际模型版本、usage 和计费必须逐条保存；本地模型的短 revision 必须在下载后解析并记录完整 commit。任何价格过期、模型别名变化或 effort 参数不合法，都必须生成新目录版本，不能原地改写 v1。

执行前仍须完成：完整 HF revision、Gemma 条款接受、本地模型下载及 A100 40GB 显存 smoke、独立 inference 环境、answerability 和 fixture sidecar、system prompt 与生成参数、质量 rubric、GPU 预算和停止条件。以上任一项未完成时，`execution_ready` 保持 `false`。

## 3. 非训练基线

以下基线必须全部报告，不计入训练任务数，但记录计算和调用成本：

| ID | 基线 | 作用 |
|---|---|---|
| B0 | 固定高质量配置 | 质量参考和主要非劣基线 |
| B1 | 固定最低价合法配置 | 成本下界参考，不保证质量 |
| B2 | 随机合法候选 | 检查指标和策略实现 |
| B3 | 透明规则 | 任务族、风险、长度和能力规则 |
| B4 | 五档 oracle 映射 | 测量五档抽象本身的损失 |
| B5 | 全信息逐请求 oracle | 理论上界，不可部署 |
| B6 | 通用 LLM 目录选择器 | 零训练自然语言基线，需单列调用成本 |

B6 只有获得调用预算后才执行。其结果必须经过目录 allow-list 校验，且不能把自报置信度当成校准概率。

## 4. 学习方案

### 4.1 第一轮架构

| ID | 架构 | 请求表示 | 候选表示 | 目的 |
|---|---|---|---|---|
| M0 | 冻结 embedding + 线性/树模型 | 固定 embedding/结构化特征 | 结构化特征 | 最低复杂度学习基线 |
| M1 | 五档有序模型 | 请求编码 | 固定能力阶梯 | 检验五档假设 |
| M2 | 固定候选多头 MLP | 共享请求编码 | 固定 route ID | 固定目录强基线 |
| M3 | 候选双编码评分器 | 请求编码 | 结构化候选编码 | 推荐主线 |

M1 只有候选配置近似单调且每档具有可识别路线价值时才进入正式比较。阶梯不成立时，应记录该假设被否定，而不是强制制造五档标签。

M0 已完成合成矩阵冒烟，覆盖固定候选、整候选留出、价格和顺序不变性，以及训练拒绝验证记录。读出提供质量排序分数，正式概率与风险门槛仍依赖独立校准和目标矩阵。[M0 合成验证](../../reports/validation-implementation-2026-11-29.md#m0-学习基线与冷启动候选)

### 4.2 扩展架构

仅在 M0--M3 无法达到预注册门槛且仍有预算时考虑：

- M4：请求--候选 cross-encoder；
- M5：候选集合/listwise 模型；
- M6：双编码召回 Top-K + cross-encoder 重排；
- M7：开放模型支持时的 LoRA/adapter 路由器。

扩展方案必须与最接近的简单控制组匹配训练数据、步数和候选输入，不能只报告绝对结果。

## 5. 候选表示消融

对入围架构至少比较：

| ID | 候选输入 | 要回答的问题 |
|---|---|---|
| R0 | 仅模型 ID | 是否只记住固定候选 |
| R1 | 仅结构化元数据 | 元数据能否支持目录迁移 |
| R2 | 元数据 + train-only 能力画像 | 实测画像带来多少收益 |
| R3 | 元数据 + 画像 + ID 残差 | 身份信息是否仍有增益 |

能力画像只能由 train 或独立探针集生成。不得把 validation、calibration 或 test outcome 汇总后作为模型输入，否则会形成标签泄漏。

价格不进入纯质量头。若使用共享多任务网络，必须通过输入 mask、独立分支或梯度隔离，验证改变价格不会改变同一请求--候选的质量预测。

## 6. 损失函数消融

| ID | 训练目标 | 说明 |
|---|---|---|
| L0 | 质量通过 BCE | 必须保留的概率基线 |
| L1 | BCE + pairwise ranking | 学习候选相对表现 |
| L2 | BCE + token/时延多任务 | 联合预测质量和资源 |
| L3 | BCE + ranking + 多任务 | 完整目标，需检查负迁移 |

排序损失只能是辅助目标，不能替代绝对质量是否达标的监督。多任务损失在组合前必须做量纲或梯度规模检查，并报告每个分量。

类别不均衡时可以比较 class weight、focal/asymmetric loss，但只能在 validation 上选择；不能以牺牲关键失败召回换取总体损失下降。

## 7. 训练策略消融

按成本从低到高：

1. 固定 embedding + 轻量分类/回归器；
2. 冻结编码器，只训练交互头；
3. 解冻最后一层或最后一个 block；
4. 支持时使用 LoRA/adapter；
5. 只有前述方案不足且预算允许时才讨论更多层解冻。

冻结与解冻实验必须：

- 使用同一个初始化 checkpoint；
- 使用相同数据顺序和训练步数；
- 区分头部学习率与 encoder/adapter 学习率；
- 报告可训练参数、设备、精度、时间和峰值资源；
- 审计目标层发生变化、冻结层保持不变。

不能同时改变解冻范围和额外训练步数后，把收益归因于解冻。

## 8. 首轮超参数空间

候选范围：

```text
hidden_dim:              {128, 256}
dropout:                 {0.0, 0.1}
head_learning_rate:      {1e-4, 3e-4, 1e-3}
encoder_adapter_lr:      {5e-6, 2e-5}
weight_decay:            {0.0, 0.01}
ranking_loss_weight:     {0.0, 0.2}
```

- 不执行完整笛卡尔积；
- 使用预先生成并保存的随机搜索列表；
- 有效 batch 在硬件可承受范围内固定，物理 batch 与 accumulation 分别记录；
- epoch 上限、patience、验证间隔和 checkpoint 指标在训练前冻结；
- 输入最大长度、上下文摘要和截断策略属于输入表示实验，不能暗中混入学习率搜索；
- 超参范围可在公开矩阵 smoke 后修订一次，修订后重新版本化并冻结。

## 9. 训练预算：最多 40 个任务

这是正式执行前待批准的预算上限，不代表当前已经获得训练或 API 授权，也不代表各任务等算力。

| 阶段 | 上限 | 设计 |
|---|---:|---|
| A：架构初筛 | 8 | M0--M3，每类最多 2 个预注册配置，单 seed |
| B：小范围调参 | 10 | 前 2 个方案各 5 次固定随机搜索 |
| C：受控消融 | 8 | 表示、画像、损失和解冻的配对实验 |
| D：多 seed 复验 | 9 | 两名 finalist + 一个学习基线，各 3 seeds |
| E：失败修复储备 | 5 | 仅实现缺陷、环境失败或必要匹配对照 |
| 合计 | 40 | 上限到达即冻结结论 |

同时设置：

- `max_training_runs = 40`；
- `max_device_hours`：先通过 smoke 实测后填写；
- `max_wall_time_per_run`：先通过 smoke 实测后填写；
- `max_failed_runs`：执行前冻结；
- `max_paid_inference_budget`：与候选结果采样单独管理。

任一预算耗尽即停止，不用 shadow-test 继续筛选。

## 10. 分阶段选择流程

### S0：公开矩阵与实现 smoke

- 验证数据 schema、mask、损失和 checkpoint 重载；
- 只检查实现正确性和单位耗时；
- 不使用目标 shadow-test。

### S1：单 seed 架构初筛

- 固定数据、训练上限、初始化策略和 seed；
- 比较 M0--M3；
- 淘汰违反硬约束、明显不稳定或不如简单基线的方案；
- 不把单 seed 差异写成稳定结论。

### S2：小范围随机搜索

- 仅前两名架构；
- 每个架构最多五个预注册组合；
- validation 选择超参和 checkpoint；
- 选择最多两个 finalist。

### S3：配对消融

- 每次只改变一个主要因素；
- 候选表示、能力画像、损失和训练策略分别比较；
- 必要匹配对照优先于继续扩大搜索。

### S4：多 seed 复验

- 两个 finalist 和一个学习型基线；
- 建议 seeds `{17, 42, 73}`；
- 报告均值、标准差、范围和逐 seed 结果；
- 差异接近噪声时报告未分出优劣，不挑最好 seed。

### S5：独立校准和策略冻结

- 架构、超参、checkpoint 规则和候选清单先冻结；
- calibration-fit 仅用于概率校准和阈值拟合；
- 若需要统计风险界，calibration-cert 独立用于覆盖或风险认证；
- calibration-cert 不参与再次选择温度、阈值或模型；
- 冻结最终 policy 和 fallback。

离线工具已用合成分数验证 `calibration-fit` 和 `calibration-cert` 的关联组隔离、策略哈希固定及缺测行为。演示中按关联组计算覆盖和已覆盖组的失败风险，并另报请求级覆盖。正式组级阈值和分数来源须随目标候选策略冻结。[合成认证记录](../../reports/validation-implementation-2026-11-29.md#候选质量分数的校准与独立认证)

### S6：一次性盲测

- shadow-test 只运行一次；
- 与 B0--B5 和预注册 finalists 比较；
- 读取错误后发生的任何修改进入下一版本；
- 下一版本需要新的盲测集或明确降级为开发测试。

## 11. 临时校准与最终校准

多方案在 validation 上比较时，需要将概率转为策略输出。此时不得反复使用最终 calibration。

推荐：

- 从 train 内部建立临时 calibration fold，或使用 cross-fitting；
- 临时校准只服务 validation 上的模型和策略比较；
- 最终方案冻结后才打开 calibration-fit；
- temperature/Platt 作为首选；
- isotonic 仅在有效样本充分时使用；
- 未经 calibration-cert 验证的概率不能宣称逐请求风险保证。

## 12. 选择指标

### 12.1 主要 operating point

预注册形式：

```text
在相对固定高质量配置的质量差不低于 -delta、
关键失败率不超过上限、SLA满足的条件下，
最小化每请求完整总成本。
```

`delta`、质量门槛、关键失败上限、deadline 和最小有意义节省比例，在看到 shadow-test 前根据业务损失和试点置信区间冻结。

### 12.2 完整成本

必须包含：

- 路由器推理；
- 检索和工具；
- 首次候选生成；
- 结果校验；
- 超时、provider retry；
- 语义升级和第二次调用。

允许 abstain 时，同时报告全流量指标、自动处理 coverage 和条件指标，避免只处理简单请求制造高质量低成本结果。

### 12.3 报告指标

- 最终质量通过率及质量差；
- 关键失败数、错误类型和置信区间；
- 平均、中位和 P95 每请求实际费用；
- 每个质量通过请求的费用；
- TTFT 和总时延 P50/P95/P99；
- SLA 违反、retry、升级和 abstain 比例；
- 相对全信息 oracle 的 cost/utility regret；
- 新模型、模型家族、任务域和长上下文切片；
- 校准误差、Brier score 和风险--覆盖曲线。

route accuracy 只作为诊断指标，不作为主要选择标准。不同组件的 P95 不能直接相加当作端到端 P95。

## 13. 核心消融

按优先级：

1. 去掉模型 ID；
2. 去掉实测能力画像；
3. 去掉完整多轮上下文；
4. 去掉 pairwise 辅助损失；
5. 仅质量目标 vs 多任务目标；
6. 冻结 vs 末层解冻的匹配对照；
7. 候选名称匿名化和随机重排；
8. 价格变化时质量输出不变、策略选择变化；
9. 新模型零样本 vs 独立探针少样本；
10. 候选池增删和目录漂移。

前 3 项直接检验系统是在学习任务--能力匹配，还是利用模型身份或表面特征。

## 14. 统计比较

- 最终请求结果按 conversation/family 做配对 cluster bootstrap；
- 重复生成嵌套在请求族内，不能当作新增独立请求；
- 多个训练 seed 报告稳定性，不能当作三倍测试样本；
- 主要比较限定为两名 finalist 对固定高质量基线；
- 多项显著性检验按预注册方法校正；
- 其余分析标记为探索性；
- 同时报告效应量和区间，不只报告显著性；
- 公开矩阵缺少可靠时延时标记缺失，模拟值不能冒充实测。

### 端到端配对回放工具

`scripts/evaluate_candidate_economic_replay.py` 接收冻结请求 JSONL、端到端测量记录 JSONL 和策略 JSON。每条请求分别对应 `selected` 和 `fixed` 两个已执行的工作流，测量记录绑定 `request_id`、完整请求的 `request_sha256` 和该工作流的 `policy_sha256`。`status` 取 `completed`、`abstained`、`timeout` 或 `error`。测量字段为 `quality_pass`、`critical_failure`、`rubric_sha256`、`end_to_end_ms`、`currency`、`price_version` 和 `cost_components`。只有完成后才记录已评分的质量标签，质量和关键失败标签必须绑定同一评分准则。按工作流记录路由、检索和工具、首次生成、验证、重试及升级六项费用，没有发生的环节明确记录 0，缺失值或与冻结价格版本不一致的值保留为未知。实现中的组件和可运行构造见测试夹具。[离线工具](../../scripts/evaluate_candidate_economic_replay.py) · [测量结构示例](../../tests/test_candidate_shadow.py)

策略提供两工作流的 `arm_policy_sha256`、`rubric_sha256`、`price_version`、`currency`、`deadline_ms`、`deadline_violation_max`、`quality_min`、`noninferiority_margin`、`critical_failure_max` 和 `minimum_cost_saving`。按同场景家族、同会话以及规范化对话重复关系聚类，保留同一请求的两条路线进行重采样。节省比例按全部请求的两路线总成本计算。当前回放使用质量差与节省比例的配对区间下端，以及质量下限、关键失败和 deadline 违约的样本点估计。点估计通过只说明已观察样本符合阈值。每项主要指标需要完整数据和至少 30 个独立分组。[合成回放验证](../../reports/validation-implementation-2026-11-29.md#候选方案的配对经济性回放)

双候选回放加 `--finalists --expected-policy-sha256 <预先冻结的策略文件哈希>`。策略的 `arm_policy_sha256` 保留 `fixed` 并登记两个不同候选标识。`request_set_sha256` 绑定排序后的请求 ID 及各请求完整内容哈希，`familywise_alpha` 提供本组比较的显著性水平。测量记录的 `arm` 取对应候选标识或 `fixed`，两项候选比较共用同一批固定路线记录。合成验证采用 Bonferroni，把总体水平分给两候选各自的质量和成本单侧下界，共四项。任何一组缺测仍保留四项分配。区间沿用配对聚类 bootstrap 的近似口径。正式采用的校正方法、阈值及实际费用和 SLA 证据待独立冻结。[双候选合成回放](../../reports/validation-implementation-2026-11-29.md#双候选回放的多重比较校正)

## 15. 实验台账

每次任务记录：

```text
experiment_id
parent_or_control_id
hypothesis
single_primary_change
code_sha
data_and_split_hash
catalog/profile/rubric/price/policy_version
seed
initial_checkpoint
hyperparameters
device_and_precision
trainable_parameters
steps_and_examples
wall_time_and_peak_resource
checkpoint_selection_metric
validation_metrics
early_stop_reason
artifact_hash
status_and_failure_type
counts_against_budget
```

环境失败、实现失败、数值失败和真实负结果必须分开。失败修复储备不能转为任意扩大搜索的预算。

## 16. 停止条件

立即停止并修复协议：

- 分区泄漏或候选能力画像污染；
- 标签、catalog、price 或 rubric 版本不一致；
- 数据矩阵错位或候选 mask 错误；
- loss 非有限、checkpoint 无法重载或输出 schema 不一致；
- test/shadow-test 被用于选择。

停止扩大搜索并分析：

- 单一候选几乎完全支配，缺乏路由价值；
- 有效独立请求或关键切片样本不足；
- validation 收益小于预注册最小有意义改进；
- 简单基线达到相近收益，而复杂模型超出时延或资源预算；
- 多 seed 差异大于方案间差异；
- 数据或评审噪声使质量标签不可重复；
- 任一训练、设备小时或费用预算耗尽。

## 17. 执行前阻塞项

开始正式目标训练前仍需：

1. 候选模型/API 及合法 reasoning effort；
2. 目标结果矩阵或公开矩阵的内部 schema；
3. 质量 rubric、关键失败和业务损失；
4. 价格、SLA、调用和训练预算；
5. calibration-fit/calibration-cert/shadow-test 分区；
6. 训练设备和单位任务 smoke 时间；
7. 最终实验次数、设备小时和失败预算批准。

在这些输入未冻结前，可以开发配置、数据加载、基线和 smoke，不启动付费采样，也不产生目标业务性能结论。
