# public-screen-v4b：4B 批量公开开发筛选

日期：2026-09-30。**120/120 条真实 4B 候选推理及严格评分完成；原冻结 9B 扩模门禁未通过，路由训练未获放行。**

## 先前启动故障与修复

v4 正式执行首次启动耗时 55.078 秒，在首批开始后因 Transformers 5.17 默认将 `apply_chat_template(tokenize=True)` 返回 `BatchEncoding`、而非整数 token 列表，传入 vLLM 后触发类型错误。原始状态为 attempted 8、completed 0，不是 0/8 质量结果。失败证据保留在 `reports/evidence/public-screen-v4-batch8-4b-quality-v1/`，原计划及代码没有被覆盖。

v4b 独立版本改为显式 `return_dict=False`，并在模型加载前逐题要求 `list[int]`、1–4096 token；服务器实际 120 条范围 34–246 token。相同模型 revision、公开数据、各题输出上限、批次、checker 与 900 秒总预算不变。前置 v4 合成吞吐探针仍可用于容量预测；其中旧的公开题目长度预检不作为有效长度证据。v4b 计划单独冻结并绑定旧可行性 evidence。

## 实际运行

- GPU：单张 NVIDIA A100-PCIE-40GB；模型：Qwen/Qwen3.5-4B 固定 revision；vLLM 0.30.0、PyTorch 2.13.0+cu130、CUDA 13.0、BF16、原生采样器、greedy、non-thinking。
- 输入：IFEval、GSM8K、BBH 各 40 条，共 120 条 `screening_dev`，按固定 batch-8 分为 15 组；原各题 cap 保持不变。
- 执行：120/120 成功返回，15/15 组完成；整轮 wall 259.407 秒，无 timeout、OOM、评分器错误、重试或付费 LLM API 调用。批处理完成耗时不是在线单请求时延；`economic_evaluable=false`。

| 来源 | 严格通过 | 规则不匹配 | 达到输出上限 |
|---|---:|---:|---:|
| IFEval | 31/40 | 6 | 3 |
| GSM8K | 21/40 | 1 | 18 |
| BBH | 15/40 | 24 | 1 |
| 合计 | **67/120** | **31** | **22** |

`length` 结束单列为截断/预算耗尽，不计作语义不匹配，也不推断模型在更高预算下是否能答对。原预冻结 `expansion_gate=false`、`semantic_evaluable=false`，因为 22 条截断；不能把 67/120 宣称完整模型能力，更不能据此直接训练路由器或称独立测试。公开题可能被模型预训练接触，仅作开发筛选，不是企业真实请求。

在另行冻结的下一版研究问题中，可将“模型＋当前 token 预算”视为候选配置，并把预算耗尽计为配置未完成请求，同时独立披露 31 条真实规则错误。该新定义不追溯修改本轮原门禁，也不等于已验证 9B 或已具备经济收益。

## 证据与验证

本地 `v4b.load_evidence()` 对冻结数据、计划、前置可行性证据、120 条请求绑定、全部原始响应与官方/冻结评分器进行重放通过；本地全量 unittest 208/208 通过，独立审查未发现 P1/P2。原始文件：

- `reports/evidence/public-screen-v4b-batch8-4b-quality-v1/run.json` SHA-256 `9be6c6d3b0f8eb73f5fdc27156642a4194f9611e34d19aa7309010952844298a`；
- 同目录 `outcomes.jsonl` SHA-256 `cfac594723e49af3a85e41fbe2a9e773f3e661a0df8e1b82028b4273de7e81b0`；
- 同目录 `plan.json` SHA-256 `e9f0658fcb88fbcc12ff0d70c3dd1db5fff5bb9119c925149e0ca13690decaa9`；
- `reports/evidence/public-screen-v4b-batch8-4b-quality-v1.log` SHA-256 `9ea721cfde6be64230e7ffb0ae8b0867f3bfd1f4422706d079cee13bc6bfbae3`。

原始证据及日志还复制到当前服务器 `/mnt/laya-enterprise-router-evidence/2026-09-30/`，本地副本可在实例释放后继续复核。
