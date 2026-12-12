# Google Compute Engine 上的 Laya CPU 验证基线

2026-11-29 UTC。阶段 1 通过。现有 CPU VM 完成了环境校验、真实权重 CLI 和 HTTP 冒烟，以及 240 条 v3 基础 validation 回放。本次实验使用 v2 `run-3` 权重，评估数据为 AI 合成 v3 开发集。

## 实验环境与可复现输入

| 项目 | 实际配置 |
|---|---|
| VM | `instance-20261129-023654`，`us-central1-a`，`e2-standard-2` |
| 计算 | Intel Broadwell，2 vCPU，7.8 GiB 可见内存，CPU FP32 |
| 系统与运行时 | Debian 13.7 x86_64，Python 3.13.5，PyTorch 2.11.0+cpu，Laya 0.3.21，uv 0.11.10 |
| 源码 | `e7dd0e750e107249a27f3cbd94952ba1e10360f1`，复制的仓库文件与该提交一致 |
| 权重 | `checkpoints/run-3`，温度约 2.53，旧策略关闭自动 `skip` |
| 基础验证集 | `data-v3/validation.jsonl`，240 条，三类各 80 条 |
| 长请求数据 | `data-v3-long/validation.jsonl`，80 条，仅校验文件、分区和条数 |
| 批量与线程 | 60 个 batch，每批 4 条；常驻路径另串行跑 240 条。评估进程 2 个 intra-op 线程、1 个 inter-op 线程，两条路径各排除 5 次预热 |

37 个输入文件在 VM 上逐项校验通过。直传速度偏低，最终在 VM 上用锁定 revision 的多语言基础权重和本机导出的决策张量按原始 SafeTensors 布局复原。所得完整权重与本机 `run-3` 的 SHA-256 完全一致。评估进程只接触两份 validation 数据；train、calibration、test 和 challenge 数据均未迁移或读取。首次环境和冒烟运行开始于 03:07:16，成功评估重试从 03:10:00 运行至 03:17:45。[输入清单](evidence/gce-cpu-baseline-2026-11-29/INPUTS.sha256) · [环境记录](evidence/gce-cpu-baseline-2026-11-29/evidence/environment.txt) · [安装包版本](evidence/gce-cpu-baseline-2026-11-29/evidence/packages.freeze.txt) · [权重复原脚本](evidence/gce-cpu-baseline-2026-11-29/.recovery-input/reconstruct.py)

## 功能验证

- **单测 23/23 通过。** 覆盖 runtime、协议、策略及四项结构拆分边界。会遍历长请求全部分区的结构用例未进入这次定向集合。[单测日志](evidence/gce-cpu-baseline-2026-11-29/evidence/unittest.txt)
- **真实 CLI 单请求通过。** 旧模型对运维手册请求的原始决定为 `skip`，策略回退为 `retrieve`。[CLI 响应](evidence/gce-cpu-baseline-2026-11-29/evidence/cli.json)
- **真实 HTTP 通过。** `/health` 返回 CPU ready，`/route` 的三个合法输入返回 200，空 state 和额外 schema 均返回 422。三个合法响应都返回 `retrieve`，外部 RAG 调用计数均为 0。这里验收接口和回退契约，分类质量见 validation 结果。[HTTP 响应](evidence/gce-cpu-baseline-2026-11-29/evidence/api.json) · [服务日志](evidence/gce-cpu-baseline-2026-11-29/evidence/api-server.log)

## 基础 validation 结果

| 指标 | 原始分类 | 应用旧策略 |
|---|---:|---:|
| 三类准确率 | 114/240（47.50%） | 100/240（41.67%） |
| Macro F1 | 0.4720 | 0.3248 |
| 企业资料请求的 retrieve 召回 | 52/80（65.00%） | 66/80（82.50%） |
| 非检索请求被路由为 retrieve | 33/160（20.63%） | 92/160（57.50%） |
| gold skip 正确处理率 | 28/80（35.00%） | 0/80（0.00%） |
| gold clarify 召回 | 34/80（42.50%） | 34/80（42.50%） |

240 条均产生有限 logits，输入截断 0 条。批量原始分类和逐条 Agent 分类在本次回放中一致。表中的 retrieve 是路由决定，运行中没有调用真实 RAG。逐条预测、混淆矩阵、领域分项、单条概率契约检查和计时口径均已归档。[完整评估 JSON](evidence/gce-cpu-baseline-2026-11-29/evidence/validation.json)

## 时间与资源

| 指标 | 实测 |
|---|---:|
| 冷 CLI，从子进程启动到完成 | 19.68 s |
| 冷 API，从子进程启动到 health ready | 19.03 s |
| 预热后 batch 4 模型前向 P50 / P95 | 3,407.52 / 3,609.60 ms 每批 |
| 预热后逐条 Agent 加策略 P50 / P95 | 887.88 / 995.39 ms 每请求 |
| 评估进程加载和整轮回放耗时 | 458.57 s |
| 评估进程峰值 RSS | 2,997,184 KiB（2.86 GiB） |

逐条计时包括分词、前向、解码和策略，排除权重加载、HTTP 和外部后端。批量计时排除预编码和 collate。冷启动是新进程测量，未清空 OS 文件缓存。结果来自单次实验的一台 VM；没有测线上并发或端到端业务耗时。[评估计时](evidence/gce-cpu-baseline-2026-11-29/evidence/validation.json) · [CLI 冷启动](evidence/gce-cpu-baseline-2026-11-29/evidence/cli.json) · [API 冷启动](evidence/gce-cpu-baseline-2026-11-29/evidence/api.json)

## 执行偏差与结论

首轮通过单测、CLI 和 HTTP 冒烟后，在批量评估开始前因线程数断言退出。环境变量请求 2 个线程，但进程实际默认 1 个。重试脚本调用 `torch.set_num_threads(2)` 并核对有效值，只重跑 validation。首轮日志、重试脚本、重试日志和证据哈希均保留。机器可读证据目录内可运行 `shasum -a 256 -c EVIDENCE.sha256` 复核完整性。[首轮日志](evidence/gce-cpu-baseline-2026-11-29/evidence/run.log) · [重试脚本](evidence/gce-cpu-baseline-2026-11-29/baseline-retry.py) · [重试日志](evidence/gce-cpu-baseline-2026-11-29/evidence/retry-validation.log) · [证据哈希](evidence/gce-cpu-baseline-2026-11-29/EVIDENCE.sha256)

这台 VM 能完成 CPU 功能验证和离线回放，逐条 P95 高于原计划的交互决策目标。该结果可用于论文的云端 CPU 基线及旧策略误触发分析。E3 权重恢复、长路径 Stage 2L-B、正式校准和独立盲测仍是后续阶段。[原验收计划](../docs/plans/2026-09-28-rag-routing-precision.md)
