# Pilot seed v1：L0 Qwen3.5-4B 实际结果

日期：2026-09-29  
证据范围：单候选 seed 可行性，不是路由训练、独立测试或生产验收

## 执行结论

在 NVIDIA A100-PCIE-40GB 上，`Qwen/Qwen3.5-4B` BF16 non-thinking 配置完成 `pilot-seed-v1` 全部 60 条真实本地推理。60/60 执行成功，严格 verifier 通过 57 条、失败 3 条；没有 OOM、timeout、截断、执行错误或重试。付费 LLM API 调用为 0。

该结果说明 L0 已能覆盖 95% 的小型确定性 seed，validation 为 12/12。这个 seed 对 L0 已接近天花板，当前证据不支持立即花费 GPU 下载并运行更大模型；应先增加有区分度且仍可复核的任务，或明确本轮只验证执行矩阵基础设施。

## 冻结配置

- candidate：`l0-qwen35-4b-bf16-nonthinking`
- model revision：`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Transformers commit：`a73a2ba70af1d0c4998555ac4e9a79a6210f1ccf`
- precision：BF16；量化：无；language-model-only
- generation：thinking off，temperature 0.7，top-p 0.8，top-k 20，max-new-tokens 128
- seed：20260929；repeat：1；retry：0
- 硬 wall budget：1,200 秒；实际运行：38.539 秒

运行计划 SHA256：`939160bc24de3f5ba4b332913bbbb9caeec345a5844ffb076821406756c7ee18`。

## 质量结果

| 范围 | 通过 | 失败 | 通过率 |
|---|---:|---:|---:|
| 全部 | 57 | 3 | 95.00% |
| train | 45 | 3 | 93.75% |
| validation | 12 | 0 | 100.00% |
| self-contained | 20 | 0 | 100.00% |
| fixture-backed | 19 | 1 | 95.00% |
| clarification-expected | 18 | 2 | 90.00% |

三条失败均为 `answer_or_schema_mismatch`：

1. `pilot-seed-v1-stock_total-02`：模型返回 `{"result":11}`，未正确合计 fixture 中的数值。
2. `pilot-seed-v1-missing_currency-04`：模型把未缺失的规范字段也加入 `missing_fields`。
3. `pilot-seed-v1-missing_target-02`：同样过度列出未缺失字段，且顺序与 contract 不符。

这些是实际质量失败，不是基础设施失败；没有因此重跑或修改 rubric。

## 时延与资源

| 指标 | 实测 |
|---|---:|
| 模型加载 | 3.952 秒 |
| 全运行 wall time | 38.539 秒 |
| 每请求平均完成时延 | 568.29 ms |
| P50 | 481.59 ms |
| P95 | 922.66 ms |
| P99 | 1,275.17 ms |
| 输出 token 总数 | 692 |
| 平均输出 token | 11.53 |
| 最大输出 token | 26 |
| 峰值 allocated | 8,512,957,440 bytes |
| 峰值 reserved | 8,529,117,184 bytes（约 7.94 GiB） |

计时来自非流式 Transformers generate，真实 TTFT 未测并保持 null；不包含线上网络、排队、多模型切换或动态加载。运行结束后 GPU 为 0 MiB / 0%。

## 成本

MatPool 页面在收尾时显示实例价格 `￥2.80/小时`，页面当时显示累计费用 `￥2.19`、时长 `47分钟`；这只是页面快照，最终账单以平台为准。按实际推理 wall time 粗分摊，38.539 秒对应约 `￥0.030`，但实例下载、准备和空闲时间仍按整段租用计费，不能用该数字代替账单。

## 证据

- `reports/evidence/pilot-seed-v1-l0-qwen35-4b-v1/run.json`，SHA256 `e1eeb8f96a54c3a1743b041aa90b88692a79a5fbb8d7a346d70e183b39a4056f`
- `reports/evidence/pilot-seed-v1-l0-qwen35-4b-v1/outcomes.jsonl`，SHA256 `9b24e1e7f1553312be1985b0b9665f8b3638d7cb6df59382c5743b4228ff464c`

证据已复制回本地。当前不继续运行 L1/L2/L3，避免在 seed 区分度不足时追加 GPU 成本。
