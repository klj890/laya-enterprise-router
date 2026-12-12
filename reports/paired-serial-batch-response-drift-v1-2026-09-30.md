# 12 题面板的串行与批处理响应漂移审计

日期：2026-09-30。范围仅为此前从公开 `screening_dev` 盲选的 12 题、4B/9B 各一条，共 24 个配对结果。**不是新样本，也不是独立测试。** 本审计不重新生成响应、不改原评分。

## 配对与配置核对

按 `candidate + request_id` 将串行 24 条分别与 4B/9B 批处理原始 outcome 配对：24/24 均有唯一对应，请求 SHA-256 与输入 token 数均一致。对应计划的模型 revision、权重文件 SHA-256、模型配置身份、BF16、vLLM 0.30.0、non-thinking、greedy 种子、逐题原 cap 一致；两种 runner 实际传入的 `SamplingParams` 字段一致。执行模式不同：批处理 `max_num_seqs=8`、并发/组大小 8；串行 `max_num_seqs=1`、C=1/batch1，且为真实 TTFT 打开 stats。不能把 `temperature=0` 解释为跨模式逐字节确定。

| 候选/来源 | 配对数 | 响应逐字相同 | 批处理严格通过 | 串行严格通过 |
|---|---:|---:|---:|---:|
| 4B / BBH | 4 | 4 | 2 | 2 |
| 4B / GSM8K | 4 | 1 | 3 | 3 |
| 4B / IFEval | 4 | 1 | 3 | 4 |
| 9B / BBH | 4 | 4 | 1 | 1 |
| 9B / GSM8K | 4 | 2 | 4 | 4 |
| 9B / IFEval | 4 | 1 | 3 | 3 |
| **合计** | **24** | **13** | **16** | **17** |

共 11/24 响应内容变化，截断状态 0/24 翻转，严格通过状态 1/24 翻转。唯一翻转为 4B 的 IFEval 请求 `public-screen-v1:ifeval:1f854431879106d26b66f1537dfea8a3cf639b2f0232b92ade331ab872d8be60`：批处理失败（291 输出 token），串行通过（311 输出 token）；两次均正常 `stop`，均未截断。这里记录的是执行漂移，不足以将改善因果归于 batch 大小、stats 开关或任何单个因素。

## 对后续路由实验的约束

候选配置身份必须包含执行模式和原 cap；批处理 outcome 与串行 outcome 不得混合成同一个训练标签。120 题质量筛选仍使用原批处理口径，12 题串行面板仍只作单请求时延及模式敏感性诊断。未来若要训练线上 C=1 路由，需在新的、分组隔离请求集上用目标执行模式产生完整候选矩阵，预先冻结重跑/评分协议，并报告响应与标签稳定性。当前正式训练门禁不变：双模型开发 oracle 81/120 < 96/120。

## 可追溯证据

- 4B 批处理：`reports/evidence/public-screen-v4b-batch8-4b-quality-v1/outcomes.jsonl`，SHA-256 `cfac594723e49af3a85e41fbe2a9e773f3e661a0df8e1b82028b4273de7e81b0`。
- 9B 批处理：`reports/evidence/paired-screen-next-v1/run/outcomes.jsonl`，SHA-256 `65cd92c61509ec08ea4ac80df5505503e21a92aa98d5207625de7a1589a17aee`。
- 串行面板：`reports/evidence/paired-serial-latency-v1/run/outcomes.jsonl`，SHA-256 `4482d9e7fb65e7db5a4e3d33fe5156e415b52372c67e80ef413238267cf4e35c`。
- 身份、生成和执行字段见相邻的 `plan.json`；具体 `SamplingParams` 见 `src/enterprise_router/public_screen_v4b_batch_quality.py`、`src/enterprise_router/paired_screen_next.py`、`src/enterprise_router/paired_serial_latency.py`。
