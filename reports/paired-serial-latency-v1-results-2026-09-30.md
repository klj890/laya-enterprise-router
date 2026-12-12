# paired-serial-latency-v1：4B/9B 单请求小面板

日期：2026-09-30。结论：**12题×2模型串行推理完整完成并双端重放；9B在该小面板的总时延中位数高于4B，但不能据此宣称线上SLA或全量经济效益。** 上游120题公开质量 oracle 81/120，未达96门槛，正式路由训练仍不得开始。

## 冻结协议与计时口径

在不读取两模型的通过、失败或输出的情况下，仅凭原120题的来源、输入字符长度、原output cap和固定SHA-256，IFEval/GSM8K/BBH各选4题（IFEval覆盖3072 token最高cap、1536及1024层）。同一12题依次使用 Qwen3.5-4B 与 Qwen3.5-9B 固定revision；单张 A100 40GB、BF16、vLLM 0.30.0、PyTorch 2.13.0+cu130、CUDA 13.0、greedy、non-thinking、驻留预热、C=1/batch1；两模型完整新响应分别用原checker重评分。总wall硬截止900秒（包含权重哈希、加载、预热、评分、模型切换），单题300秒，零重试；没有付费LLM API。

单请求 `ttft_ms` 是从本机tokenization开始到 vLLM `RequestOutput.metrics.first_token_ts` 的单调时钟差；`total_ms` 到本机拿到完整响应，包含本地tokenization/引擎完成，不含模型加载、网络、排队、业务编排和模型切换。vLLM离线 `LLM` 默认关闭 stats，独立审查先以确定性红测抓到该问题，随后显式 `disable_log_stats=False` 并纳入计划/运行时契约；取不到真实时间戳即停止，未做估算。[vLLM 0.30 构造函数](https://docs.vllm.ai/en/v0.30.0/api/vllm/entrypoints/llm/)、[指标字段](https://docs.vllm.ai/en/v0.30.0/api/vllm/v1/metrics/stats/)。

## 结果

完整24/24，阶段实际wall **330.083秒**；两模型各12条重新生成、评分成功。下表单位毫秒，均为这12题的描述性统计；不同题目输出长度不同。

| 模型 | TTFT中位数 | TTFT范围 | 总时延中位数 | 总时延范围 | 12题严格通过 | 截断 | 总输出token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 91.523 | 89.791–104.978 | 4,846.518 | 159.231–29,040.900 | 9 | 1 | 2,400 |
| 9B | 93.188 | 92.414–116.586 | 6,383.646 | 163.313–37,795.827 | 8 | 0 | 2,890 |

逐题总时延的9B/4B比值中位数约1.146，逐题差值中位数约398.488毫秒。两模型新响应的质量交叉表为共同通过7、4B独有2、9B独有1、共同未通过2。**这些数字不能与120题批处理wall互换，也不能因12题重复运行而当作新的独立样本。** 面板样本量太小，不能稳健估计P95/P99、生产负载尾延迟、模型切换开销、并发或收费成本；价格与完整请求成本仍为 `null`。

## 证据与验证

计划、上游4B/9B完整质量证据、两模型权重、运行时和24条原始响应均通过远端重放；下载本地后再次重放得到 `completed/24/330.083`。本地全仓 unittest 231/231、远端串行定向7/7。证据位于本地 `reports/evidence/paired-serial-latency-v1/run/` 和远端持久盘 `/mnt/laya-enterprise-router-evidence/paired-serial-latency-v1/`；本地执行日志 `reports/evidence/paired-serial-latency-v1/execution.log`。

三文件 SHA-256：`plan.json` `13ffaea9c0eb6f6ff28d3d0d3cb16cb01444b7f53236d82fbc6c5e33de771aa3`，`run.json` `fa229459046225485e0b8210c1486f387697373c78adb0a0a59034a807dd6203`，`outcomes.jsonl` `4482d9e7fb65e7db5a4e3d33fe5156e415b52372c67e80ef413238267cf4e35c`。

真实环境 `pip freeze --all` 已下载为 `reports/evidence/paired-serial-latency-v1/paired-runtime-pip-freeze.txt`（SHA-256 `8bf1f198bfa76ae4acc1d71e9cd1629d9c51e47f8f8bc3b4c84d84330a70dc03`），驱动版本610.57.04。`pip check` 有一项 TensorBoard 2.17.0 与 protobuf 7.36.2 的依赖冲突；本轮推理未使用 TensorBoard，但不能声称环境全依赖无冲突，原始记录见同目录 `paired-runtime-pip-check.txt`。

本轮整机时间由用户限制为约03:02–06:02 UTC最多3小时，平台不支持自动释放。现在没有新增GPU任务；证据已本地/持久盘双份回收，实例应尽快在平台释放以止费。正式研究的下一步是新的、分组隔离且可验证的请求×候选结果矩阵，以及候选质量和成本的双重门禁，而非用这12题直接训练。
