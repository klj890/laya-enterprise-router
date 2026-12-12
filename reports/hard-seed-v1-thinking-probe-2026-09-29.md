# hard-seed-v1 4B thinking 探针

日期：2026-09-29  
状态：按单请求超时门禁停止；未扩大预算、未运行 9B thinking

## 目的与范围

4B/9B non-thinking 在 hard seed 上的逐请求 oracle 只有 21/60。为判断 thinking 是否值得进入后续候选目录，复用服务器已有的 Qwen3.5-4B 权重，预注册 10 条 train-only 探针；不读取 validation/test，不下载新模型，不调用付费 API。

10 条按固定 family 顺序选择各训练 family 的 `-01`，不是按成功结果挑选。原 4B/9B non-thinking 在该子集均为 3/10。

## 协议

- Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`；
- BF16，`enable_thinking=true`，最多 2,048 个生成 token；
- 总 wall 720 秒、单请求 60 秒、外层进程 750 秒；
- 零重试；任一 timeout/OOM 立即停止；
- tokenizer 实测 `<think>`/`</think>` 为单 token 248068/248069；
- 必须恰有一个生成的关闭 marker，reasoning 与最终 JSON 分开保存和评分；
- reasoning 中的 JSON 不得用作最终答案，最终段不得做 regex 提取或 JSON 修复。

## 结果

模型加载 3.760 秒。首条 `inventory_event_replay-01` 输入 278 tokens，在生成阶段达到 60 秒单请求上限，产生 `ProbeTimeout`。运行随即按计划停止：

| 指标 | 结果 |
|---|---:|
| 总 wall | 64.427 秒 |
| 尝试 | 1/10 |
| 完成输出 | 0 |
| timeout | 1 |
| 重试 | 0 |
| 付费 API | 0 |

由于 timeout 中断发生在 `generate` 返回前，未取得可验证的 completion/token IDs，显存统计也未完成，结果中的显存 0 不能解释为模型实际未占显存。其余 9 条是未执行，不是质量失败。

## 决策

探针不满足继续门槛，也没有证据表明 thinking 提升质量。在当前 reference PyTorch kernel、2,048-token 上限和 60 秒/request 预算下，4B thinking 不适合作为低时延路由候选。

不提高预算重跑，不运行 9B thinking。下一步在本地构建 medium seed；如果未来重新评估 thinking，应先安装并验证优化 kernel，另行冻结时延/预算协议，不能把本次 timeout 当语义失败。

原始证据：`reports/evidence/hard-seed-v1-l2-qwen35-4b-thinking-probe-v1/`。

- `run.json` SHA256：`cc6405073c8c2bf04e81b0635d931ce22c39a24eb42ee219b65f75d550e72678`
- `outcomes.jsonl` SHA256：`3dc38dfb7af6d69981abecf4d84199dd7c12eed57cb0080f646a4a8c5b8b869d`

这是合成训练分区上的配置可行性诊断，不是 validation、独立测试或生产结论。

