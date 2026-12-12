# hard-seed-v1 准备与验证记录

日期：2026-09-29  
状态：历史准备记录；4B/9B 真实候选推理随后已完成，结果见 `reports/hard-seed-v1-results-2026-09-29.md`

## 结论

上一轮 `pilot-seed-v1` 上 Qwen3.5-4B 严格通过 57/60，任务过于简单，不能证明更大模型或智能路由有收益。本轮因此没有立即续租 GPU，而是在本地构造并冻结一组难度更高、仍可确定性评分的开发 seed。

`hard-seed-v1` 共 60 条 AI 合成任务，train 40 / validation 20，覆盖 5 个领域和 15 个完整 family。所有 family、conversation 均只进入一个分区；标准答案和 verifier 不进入模型输入。manifest 仍保持：

- `data_ready=true`
- `execution_ready=false`
- `training_ready=false`
- `outcome_count=0`

本文件记录执行前状态；后续 4B/9B outcome 不回填或改写这里的冻结数据证据。真实推理结果仍不是路由训练、独立测试或生产验证。

## 数据范围

| 领域 | family 数 | 请求数 | 主要能力 |
|---|---:|---:|---|
| state_arithmetic | 3 | 12 | 状态回放、阶梯整数计费、关键路径 |
| constraint_selection | 3 | 12 | 排程、预算子集、容量路径选择 |
| policy_resolution | 3 | 12 | 有效规则、来源优先级、显式替代链 |
| context_aggregation | 3 | 12 | 过滤聚合、跨表连接、事件状态 |
| clarification | 3 | 12 | 条件必填、实体歧义、单位和范围优先级 |

全部输出使用固定 contract：`{"answer": integer|string}`。评分诊断区分 JSON 无效、schema 不匹配、语义错误、截断和基础设施错误，避免把执行失败误记为模型能力失败。

## 独立验证

独立验证者从模型可见 prompt 解析数据，并用不同算法重算全部 60 条标准答案，15 个 family 全部一致。还验证了：

- train 40 / validation 20，family 和 conversation 无跨分区；
- 60 条 prompt 唯一，私有答案未进入模型输入；
- 数据、schema、协议源码 SHA256 和目录文件集审计通过；
- 严格解析器拒绝重复 key、额外字段、布尔/浮点混淆、非有限数值、代码块和尾随文字；
- focused unittest 15/15，完整仓库 unittest 119/119；
- `compileall`、`git diff --check` 和 hard-seed 离线审计通过。

`.venv` 未安装外部 `jsonschema`、`ruff` 或 `pyright`；schema 检查使用仓库冻结的严格子集检查器。因此这里不声称运行了外部标准 validator、lint 或静态类型检查。

## 固定 tokenizer 预检

使用此前下载到临时缓存的 Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` tokenizer，设置 `local_files_only=True`、offline 模式和 `enable_thinking=false`。本次预检运行没有访问网络，也没有使用 GPU 或付费 API；此前获取 tokenizer 文件不计作离线预检。

| 指标 | 数值 |
|---|---:|
| 请求数 | 60 |
| 最小 token | 124 |
| 平均 token | 490.28 |
| 中位数 token | 288 |
| 最大 token | 1,802 |
| validation 最大 token | 1,053 |
| 超过 4,096 | 0 |

tokenizer config SHA256 为 `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8`，chat template SHA256 为 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`。

## 下一次付费 GPU 的冻结协议

首个且唯一默认执行项为 Qwen3.5-4B、BF16、non-thinking、单次顺序执行 60 条：

- run plan：`data/candidate-router-v1/run-plans/hard-seed-v1-l0-qwen35-4b-v1.json`
- runner：`scripts/run_hard_candidate_seed.py`
- 输入上限 4,096 token，输出上限 128 token；
- seed `20260929`，不重试；
- runner 内 wall budget 1,200 秒，远端命令还必须加 1,250 秒外层硬超时；
- 增量保存每条 outcome，原子更新 run metadata；
- 任一 seed/hash/token 门禁失败时在加载模型前停止。

9B 不预下载、不预执行。只有 4B 出现至少 6 个语义失败且横跨至少 2 个领域时，才进入 9B non-thinking。若 4B 严格通过至少 57/60 且语义失败不超过 3，则暂停扩展；若严格通过不超过 24/60，则先审计任务难度和评分协议，不能直接用更大模型掩盖数据问题。

## 研究限制

- 这是合成开发 seed，不是独立 test、真实客户数据、领域专家验收或生产验证。
- `effective_policy_resolution` 四个变体答案均为 P6；`capacity_route_selection` 为 R3/R6/R6/R6。答案正确，但这两个 family 的答案分布偏集中。
- 当前没有候选 outcome，不能声称 hard seed 已证明 4B/9B 差异、候选互补性或路由收益。
- non-streaming runner 不测 TTFT；它记录模型加载、每条完成时延、token 和显存。线上网络、排队和动态换模时延仍未覆盖。
- 实际时租尚未冻结，费用保持 `null`；下次以平台当时价格和实际租赁时长记账。
