# 本地候选模型运行 smoke（2026-09-29）

## 结论

`Qwen/Qwen3.5-4B` 在单张 NVIDIA A100-PCIE-40GB 上以 BF16、纯语言模型、关闭 thinking 的配置成功完成 5 条 train-only 运行 smoke。该证据只证明本地候选推理链路可用，不是正式候选 outcome、模型质量评测、动态路由时延或生产结论。

本轮没有调用付费 LLM API，没有读取 calibration、test 或 challenge 分区，没有下载 9B/Gemma 权重，也没有开始 300 请求候选实验或路由器训练。

## 冻结对象

- 模型：`Qwen/Qwen3.5-4B`
- Hugging Face revision：`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Transformers source commit：`a73a2ba70af1d0c4998555ac4e9a79a6210f1ccf`
- smoke 输入：`data/candidate-router-v1/pilot-local-v1/smoke-train.jsonl`
- 输入 SHA256：`f9fdaad6d94ae86dd092b7dd42084e1e7ed4a015cc0021054ac92c78de797e6a`
- 执行脚本：`scripts/run_local_model_smoke.py`
- 脚本 SHA256：`1524d56c57c88cd827ec34bc672a1c0835b4932d103a6e14a751086289dfa622`
- 原始证据：`reports/evidence/local-inference-20260929/l0-qwen35-4b-smoke.json`
- 证据 SHA256：`fa3eda35effd360c3b2c08edfbe43463a39de13e0f3dc5c6e778baa575936dce`

## 环境和执行

- 实例系统启动时间：2026-09-29 15:51:00 +08:00
- 模型下载耗时：779 秒；镜像为 `hf-mirror.com`，关闭 Xet，单 worker
- GPU：NVIDIA A100-PCIE-40GB，42,429,251,584 bytes 可见显存
- Python：3.13.15
- PyTorch：2.11.0+cu130；CUDA runtime：13.0
- Transformers：5.17.0
- 精度：BF16；量化：无；模型一次常驻
- 生成：`enable_thinking=false`、temperature 0.7、top-p 0.8、top-k 20、最多 64 个新 token
- Transformers 原生 `generate` 没有直接等价的 presence penalty，因此有效值记录为 null，没有静默伪装成已应用
- 当前缺少 `causal_conv1d` 与 `flash-linear-attention` 优化 kernel；运行回退到正确但较慢的 PyTorch 实现

服务器与本机均通过候选数据相关 19 项 unittest。输入仅含 5 条来自不同 connected group 的 train 样本，均为规则与事实在请求中显式给出的窄任务。

## 实测

| 指标 | 结果 |
|---|---:|
| 模型加载 | 3.715 秒 |
| 5 条生成总耗时 | 15.224 秒 |
| 5 条平均端到端生成 | 3.045 秒 |
| 首条生成 | 3.630 秒 |
| 后 4 条 warm-resident 平均 | 2.899 秒 |
| 后 4 条平均吞吐 | 21.643 token/s |
| 峰值 allocated | 8,411,676,672 bytes |
| 峰值 reserved | 8,522,825,728 bytes（7.94 GiB） |
| 运行后 GPU 显存 | 0 MiB |

这是非流式 `transformers.generate` 计时，所以没有真实 TTFT；原始证据中的 `ttft_seconds` 为 null。它也不包含在线服务、排队、网络、模型切换或并发影响。

5 条输出的逻辑方向都符合“绿色继续”。其中 3 条达到 64-token 上限并被截断，所以不能据此计算正式完成率或质量分数；后续正式 outcome 需要先冻结答案可判定性、fixtures、rubric/verifier 和更合理的 lane 输出上限。

## 成本边界与止损

平台小时单价尚未记录，因此实际账单金额为未知，不能记为零。能够确认的本轮 GPU 推理仅约 15.2 秒，主要租用时间花在环境检查、依赖准备和 9.32 GB 模型下载上。权重已缓存，后续同实例或缓存仍在时不应重复下载。

本轮在 L0 smoke 成功并释放 GPU 后停止扩展。下一阶段应先在非计费环境完成 pilot 人工复核与 rubric 冻结；在这些门禁完成前，不应让 A100 空闲等待，也不应下载 9B/Gemma。
