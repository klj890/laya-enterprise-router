# public-screen-v2-feasibility 4B 执行结果

日期：2026-09-30  
状态：5/5 容量探针完成；900 秒正式筛选预算门禁未通过

## 执行范围

- 服务器：MatPool 16 区，单张 NVIDIA A100-PCIE-40GB；
- 模型：Qwen/Qwen3.5-4B，revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`；
- runtime：Python 3.12.4、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 5.17.0；
- 精度与解码：BF16、greedy、non-thinking、`min_new_tokens=max_new_tokens`；
- 数据范围：冻结的 `public-screen-v1` 120 条请求仅用于输入与容量审计，没有读取、生成或评分候选 outcome；
- 探针范围：5 次合成 token 生成，固定为 64/64、64/64、64/256、4096/64、4096/256；
- 付费 LLM API：0。

模型 revision、config、权重索引、tokenizer 与 chat template 身份均与冻结计划匹配。Qwen tokenizer 审计覆盖 40 条 IFEval mechanical witness，79 项官方 checker 与对应 token cap 全部通过。

## 结果

| 探针 | input / output tokens | generation | wall | peak reserved |
|---:|---:|---:|---:|---:|
| 0（warmup） | 64 / 64 | 3.695 秒 | 3.700 秒 | 8.51 GB |
| 1 | 64 / 64 | 2.852 秒 | 2.852 秒 | 8.51 GB |
| 2 | 64 / 256 | 11.367 秒 | 11.368 秒 | 8.51 GB |
| 3 | 4096 / 64 | 3.370 秒 | 3.370 秒 | 9.73 GB |
| 4 | 4096 / 256 | 11.867 秒 | 11.867 秒 | 9.73 GB |

- tokenizer：1.314 秒；
- 模型加载：3.120 秒；
- 总加载：4.434 秒；
- smoke 总 wall：41.763 秒；
- 后四次最小有效吞吐 `r_safe`：18.992 output tokens/s；
- 冻结公式预测完整 120 条模型时间：5327.237 秒；
- 正式筛选硬预算：900 秒；
- 门禁：`reference_infeasible`，`execution_ready=false`。

因此没有运行正式 120 条推理，也没有生成质量结果、9B 扩模授权或路由训练样本。5327 秒是冻结容量和保守吞吐公式下的预测，不是正式筛选实测 wall。

## 运行时修复记录

第一次执行在加载权重后被运行时身份校验错误停止，未发生生成。PyTorch 2.6 的 `torch.__version__` 是 `str` 子类 `TorchVersion`，原校验使用 `type(value) is str`，把有效版本错误判为缺失。修复为接受字符串子类并增加回归测试后，重新冻结只受代码 hash 影响的计划；数据、模型、探针、预算和门禁公式均未改变。修复后本地相关测试 34/34、远端 focused 测试 12/12 通过。

Transformers 同时报告缺少 `causal_conv1d` 与 `flash-linear-attention`，使用正确但较慢的 PyTorch reference fallback。该环境的正式筛选不可行，但不能把差距全部归因于单一依赖。Qwen 模型卡建议生产/高吞吐工作负载采用 vLLM 或 SGLang；若继续公开筛选，应另行冻结版本化的 optimized-engine 可行性协议，不能覆盖本结果或直接放宽当前门禁。

## 证据

- `feasibility.json`：`72e785821b96ed504dfce56ee4febc5e6ab1577cbdb1a454b003a64007f6bb55`
- evidence `plan.json`：`1ff17b927985aae85d1eacfed05e70b3240cd861769d270ccea104acb57b368f`
- 本地目录：`reports/evidence/public-screen-v2-feasibility-4b-reference-v2/`

