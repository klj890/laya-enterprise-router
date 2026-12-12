# hard-seed-v1 4B / 9B 真实候选结果

日期：2026-09-29  
状态：4B 与 9B non-thinking 对照已完成；暂停扩大候选和路由训练

## 结论

在同一张 A100 PCIe 40GB、同一运行环境和同一 60 条冻结 hard seed 上，Qwen3.5-4B 严格通过 11/60，Qwen3.5-9B 通过 16/60。两次均执行 60/60，无 OOM、截断、timeout、重试或付费 LLM API 调用。

9B 并未充分解决 hard seed：比 4B 净增 5 个通过，但仍有 44/60 失败。两个候选在 15/60 请求上呈现通过/失败分歧，其中 10 条只有 9B 通过，5 条只有 4B 通过；逐请求 oracle 合并也仅能通过 21/60（35%）。这证明存在候选互补信号，但当前绝对质量不足，不能据此训练或宣称智能路由有效。

因此停止继续下载模型。随后使用严格分离 reasoning/最终 JSON 的协议做了 10 条 train-only 4B thinking 探针；首条达到 60 秒单请求上限，运行按门禁停止，未重试、未执行 9B thinking。详见 `reports/hard-seed-v1-thinking-probe-2026-09-29.md`。下一步先重新设计中等难度层。

## 环境与冻结配置

| 项目 | 值 |
|---|---|
| GPU | NVIDIA A100-PCIE-40GB，40,960 MiB |
| Python | 3.12.4 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime | 12.4 |
| Transformers | 5.17.0 |
| accelerate | 1.15.0 |
| 4B revision | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| 9B revision | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| 精度 | BF16，无量化 |
| generation | non-thinking，temperature 0.7，top-p 0.8，top-k 20，max new tokens 128 |
| tokenizer 输入 | 124–1,802 tokens，全部低于 4,096 |

环境未安装 `causal_conv1d` 和 `flash-linear-attention`，Transformers 使用正确但较慢的 PyTorch reference fallback。时延结果只代表该环境，不能归因于模型规模之外的单一因素，也不能代表在线网络、排队或动态换模时延。

## 质量结果

| 指标 | Qwen3.5-4B | Qwen3.5-9B |
|---|---:|---:|
| 严格通过 | 11/60（18.33%） | 16/60（26.67%） |
| train | 7/40 | 9/40 |
| validation | 4/20 | 7/20 |
| 语义错误 | 41 | 42 |
| schema 错误 | 6 | 2 |
| 无效 JSON | 2 | 0 |
| 基础设施异常 | 0 | 0 |

9B 的净提升主要来自 policy resolution：4B 在该领域通过 1/12，9B 通过 9/12。两个模型在 state arithmetic 和 context aggregation 都是 0/12；9B 在 clarification 和 constraint selection 上没有单调优于 4B。

配对结果：

| 配对状态 | 请求数 |
|---|---:|
| 两者都通过 | 6 |
| 仅 9B 通过 | 10 |
| 仅 4B 通过 | 5 |
| 两者都失败 | 39 |

15/60 的候选分歧超过原计划的 10% 互补性门槛，但 oracle 只有 21/60，因此不得只报告“满足分歧门槛”而忽略绝对质量门禁。

## 时延、显存与下载

| 指标 | Qwen3.5-4B | Qwen3.5-9B |
|---|---:|---:|
| 模型加载 | 3.328 秒 | 5.706 秒 |
| 60 条 run wall | 33.889 秒 | 46.191 秒 |
| 单条平均完成时延 | 504.62 ms | 671.87 ms |
| P50 | 481.35 ms | 670.87 ms |
| P95 | 701.41 ms | 970.86 ms |
| 峰值 allocated | 8.37 GiB | 17.23 GiB |
| 峰值 reserved | 8.47 GiB | 17.40 GiB |
| 输出 token 总数 | 573 | 769 |
| 权重下载耗时 | 30分35秒 | 36分25秒 |

9B 相对 4B 的平均完成时延增加约 33.1%，P95 增加约 38.4%，峰值 reserved 约翻倍。由于两者生成 token 总量不同，端到端时延差不能全部解释为模型规模差异。

服务器在最终采集时的启动时间为 18:00:05，采集时间为 19:22:33，即已启动约 1小时22分28秒；这包含用户启动后、连接前和下载等待时间。平台本次实际时租和最终释放时间未知，因此不填写总费用。推理计算本身不足 81 秒，租赁成本主要来自环境准备与 27GB 权重下载。

## 门禁优先级修复

4B 原始 `run.json` 写入了 `expansion_decision=run_9b_nonthinking`，但同一次结果只有 11 个严格通过，也满足“通过不超过 24 时先审计难度”的更高优先级条件。原因是 runner 将 9B 扩展判断排在难度审计之前。

没有修改原始证据。runner 已修复为：不完整运行 → 低通过难度审计 → 9B 扩展 → 高通过暂停。9B 使用修复后的 runner，并正确输出 `audit_difficulty_before_expansion`。9B 执行前还完成了参考答案、分区、verifier 和跨领域失败分布审计。

## 证据哈希

| 文件 | SHA256 |
|---|---|
| 4B `run.json` | `722f809a0963b51691e913ab79320a65496f5c55d9cdadd3563f7d196e403931` |
| 4B `outcomes.jsonl` | `776827ab92e94378cc851411f1c75070b8ea84232c72e5eba7b5bf5bfaa9ad5d` |
| 9B `run.json` | `18f8a681c91f8649507aa08c535049fc505528cb0f27ac99004e7186cd4910a4` |
| 9B `outcomes.jsonl` | `74290603dcbdb6ea1544ee7844b2866af5cc2a4b040238eab0bc2940f5e31756` |

原始证据位于：

- `reports/evidence/hard-seed-v1-l0-qwen35-4b-v1/`
- `reports/evidence/hard-seed-v1-l1-qwen35-9b-v1/`

这些结果是合成开发 seed 上的真实本地候选推理，不是独立 test、真实企业数据、生产验证或客户验收。
