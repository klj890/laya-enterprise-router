# medium-seed-v1 Qwen3.5-4B 结果

日期：2026-09-29  
状态：4B non-thinking 已完成；命中难度审计门禁，未运行 9B

## 执行配置

- 模型：`Qwen/Qwen3.5-4B`
- revision：`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- 模式：non-thinking、BF16、单 A100 PCIe 40GB
- runtime：Python 3.12.4、PyTorch 2.6.0+cu124、Transformers 5.17.0
- 数据：60 条 AI 合成开发任务，train 40 / validation 20
- 生成：temperature 0.7、top_p 0.8、top_k 20、max_new_tokens 128
- 重复：1；重试：0；付费 API：0

冻结 runner、计划和输入 manifest 的 SHA256 分别为：

- runner：`6bb26e817d8e99fec428a7309bbd2dd0a4c08e1d8e5ebc77c49841b7ab50570e`
- plan：`c514b97273ffccf62d0f04bab8378d3f9ccd98bbab6f10fe852c25a30e15ca25`
- manifest：`60f99a78a3f7fdc0036dadfa30c1a02c4d665ade3aba61b21e8042ec3df53b66`

## 结果

| 指标 | 数值 |
|---|---:|
| 执行完成 | 60 / 60 |
| 严格通过 | 11 / 60（18.33%） |
| semantic mismatch | 41 |
| schema mismatch | 4 |
| invalid JSON | 4 |
| timeout / OOM / truncation / retry | 0 |
| 整轮 wall time | 29.321 s |
| 模型加载 | 3.257 s |
| 冷请求完成时延 | 1,191.84 ms |
| 热请求完成时延均值 | 417.13 ms |
| 热请求完成时延中位数 | 434.78 ms |
| 热请求完成时延 P95 | 481.31 ms |
| 峰值 allocated / reserved | 8.56 / 8.60 GB |

这里的冷/热时延为离线、单进程、串行、模型已在同一服务器的测量，不包含网络、排队和线上模型切换。`time_to_first_token_ms` 未测量。按整轮 wall time 折算约 0.0081 GPU 小时；实际租赁费用还包括启动、同步、审计和空闲时间，未取得时租，因此费用不是 0。

分区严格通过为 train 8/40、validation 3/20。validation 是受 hard-seed 结果影响后设计的开发分区，不是独立测试。

| 领域 | 通过 | 语义错误 | 格式错误 |
|---|---:|---:|---:|
| state_arithmetic | 2/12 | 10 | 0 |
| constraint_selection | 3/12 | 9 | 0 |
| policy_resolution | 5/12 | 6 | 1 |
| context_aggregation | 0/12 | 12 | 0 |
| clarification | 1/12 | 4 | 7 |

## 难度与协议审计

本轮 60/60 执行成功，无基础设施异常。独立重评分得到相同的 11 pass、41 semantic、4 schema、4 invalid JSON。即使把 8 个格式错误全部假设为通过，上限也只有 19/60，仍低于 25 条扩模下界；其中只有 4 条格式错误的内容值实际正确，仅作诊断时总计也只有 15/60。

原始输出存在明确的规则或计算错误，不能通过放宽 verifier 解决，例如：

- `inventory_event_replay-01`：输出 55，标准答案 52；
- `budget_subset_selection-01`：输出 `ABCDE`，标准答案 `AB`；
- `cross_table_join_lookup-01`：输出 15，标准答案 16；
- `unit_scope_precedence-01`：输出 300，标准答案 30。

准备阶段已对标准答案做过替代算法独立复算，60/60 一致。当前没有发现需要按模型输出修改标签或放宽评分的证据。

## 门禁决定

冻结规则规定：4B 严格通过不超过 24/60 时先审计难度，只有通过 25–53/60 且至少 6 个语义错误跨至少 2 个领域才允许运行 9B。本轮为 11/60，因此：

1. 不运行 medium 9B；
2. 不进入 300 请求矩阵或路由训练；
3. medium 原样保留为 4B 失败边界；
4. 下一步建立一次性、预冻结的 bridge 难度梯度，只先运行 4B；
5. bridge 仍属于依赖既有结果设计的开发筛选，论文最终结论必须使用未参与难度调节的独立冻结测试集。

输入 manifest 中 `outcome_count=0` 是执行前冻结状态，不应据此表述为“从未执行”。运行结果只写入独立 evidence，未事后改写输入 manifest。

## 证据

- `reports/evidence/medium-seed-v1-l0-qwen35-4b-v1/run.json`
- `reports/evidence/medium-seed-v1-l0-qwen35-4b-v1/outcomes.jsonl`

证据 SHA256：

- `run.json`：`a3549ba0e5f65d2caf351474e1b9d01e3f99d62e5fcae49af7c9b41b6db1d58b`
- `outcomes.jsonl`：`a5728ce9de279ca1ce8c758e526055b67629474a1825cd9911dd81ec6652f452`
