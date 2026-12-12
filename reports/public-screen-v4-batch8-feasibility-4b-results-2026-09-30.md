# public-screen-v4-batch8：4B 容量门禁结果

日期：2026-09-30。**三批合成探针完成，冻结容量门禁通过；尚未执行 120 条公开题目的质量筛选。**

在单张 NVIDIA A100-PCIE-40GB 上运行 Qwen/Qwen3.5-4B 固定 revision，vLLM 0.30.0、PyTorch 2.13.0+cu130、CUDA 13.0、BF16、原生采样器；无付费 LLM API。保留 `public-screen-v1` 全部 120 个 `screening_dev` 请求及原各题输出上限，仅把容量估算改为按 `(-cap, sequence_index)` 固定的 batch-8：15 组，组最大长度合计 9,728 步。没有生成或评分公开题目答案。

| 合成探针 | 每批序列数 | 每序列 input/output | 批 wall |
|---:|---:|---:|---:|
| 0（预热） | 8 | 64/64 | 2.547 秒 |
| 1 | 8 | 4096/256 | 11.101 秒 |
| 2 | 8 | 4096/1024 | 39.375 秒 |

三批所有输出均达到指定长度，未见生成错误。总 wall 114.912 秒；tokenizer 审计 1.009 秒，模型加载 31.488 秒。测量得到每序列保守速率 `r_safe=23.061 token/s`；按冻结公式预测完整批量筛选模型阶段 792.561 秒，低于 900 秒硬上限；最长组外推 watchdog 为 272 秒，低于单组 300 秒上限。`execution_ready=true` 只授权下一步受限正式执行，不保证 120 题一定能在预算内完成。

此结果不能当作 120 题质量、9B 扩模资格、路由训练数据或在线单请求时延。批处理 wall 和串行请求时延不可混算，既有串行经济门禁在该配置下 `economic_evaluable=false`。独立静态审查未发现影响本次完成结果的 P1；指出冻结早停公式对未来临界速度的试跑可能过于保守，本次三探针全部完成且未触发早停，因此不影响此结果。

后续正式筛选首次启动暴露了本探针中公开题目输入长度预检的局限：Transformers 5.17 的 `apply_chat_template(tokenize=True)` 默认返回 `BatchEncoding`，当时用 `len()` 读取到的是字段数而非 token 数。合成探针输入是明确构造的 64/4096 整数 token 列表，其吞吐测量不受影响；但不能据本轮旧预检宣称 120 题长度合规。随后在服务器上显式取得真实 `input_ids`，逐题核验 120 条为 34–246 token，均小于 4,096；修正版正式执行器还会在加载模型前重复检查。旧失败记录与本报告保留原状，不回填探针结果。

证据：`reports/evidence/public-screen-v4-batch8-4b-feasibility-v1/feasibility.json` SHA-256 `6450203cbddcba07faf69dbf947c9ff29ea4bb1c352488339a11480c9f49baab`；同目录存冻结 plan，运行日志位于 `reports/evidence/public-screen-v4-batch8-4b-feasibility-v1.log`。副本另存当前服务器 `/mnt/laya-enterprise-router-evidence/2026-09-30/v4-batch8/`。
