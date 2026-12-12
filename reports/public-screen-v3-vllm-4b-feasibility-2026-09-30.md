# public-screen-v3/v3b：vLLM 4B 容量试跑

日期：2026-09-30。状态：串行正式筛选未获放行；没有运行 120 条公开质量请求，没有产生训练 outcome。

## 环境和范围

- MatPool 16 区，单张 NVIDIA A100-PCIE-40GB；Qwen/Qwen3.5-4B 固定 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，两个权重 shard 的 SHA-256 与冻结 v3 计划一致。
- Python 3.12.4、PyTorch 2.13.0+cu130、Transformers 5.17.0、vLLM 0.30.0、CUDA 13.0、BF16，单卡，`max_num_seqs=1`，单请求串行，greedy，固定长度合成 token；无付费 LLM API。
- 公开 120 条 `screening_dev` 请求仅用于 tokenizer、输入长度与预算审计；没有调用这些请求的候选推理或评分。
- v3 原计划与数据、模型、生成长度、门禁保持不变。v3b 附录仅设置 `VLLM_USE_FLASHINFER_SAMPLER=0`、将 venv `bin` 放在 `PATH` 前部并不设置 `CUDA_HOME`，绕过 FlashInfer sampling JIT；仍使用 vLLM 的 FlashAttention2 注意力路径。这是容量探索变体，不能当作 v3 原配置的正式完成结果。

## 执行与停止

前三次 v3 启动都在生成前失败：首次找不到 `ninja`；第二次 FlashInfer JIT 用系统 CUDA 12.1 编译器，不支持 `--compress-mode=size`；第三次改用 venv CUDA 13.4 编译器时与 CUDA 13.0 头文件不兼容。三次均没有有效探针或公开质量 outcome，保留了独立错误日志和 evidence。

v3b 关闭 FlashInfer sampler 后，模型实际加载并完成前五个合成探针：

| 探针 | input / output tokens | wall |
|---:|---:|---:|
| 0（warmup） | 64 / 64 | 2.319 秒 |
| 1 | 64 / 64 | 2.306 秒 |
| 2 | 64 / 256 | 9.148 秒 |
| 3 | 4096 / 64 | 2.452 秒 |
| 4 | 4096 / 256 | 9.397 秒 |

后四次速率为 26.101–27.984 output tokens/s。若把最慢实测速率代入冻结预算公式，含已用约 133.2 秒、65,024 个输出上限、每请求 1 秒及清理 30 秒，预测约 **4,020 秒**，远超 900 秒；这只是基于五个探针的外推，不是完整 120 条实测。即便用最快实测速率且不计额外开销，65,024 / 27.984 也约为 2,324 秒。

因此在第六个 4096/3072 长探针执行期间人工 `Ctrl-C` 止损；最终文件保留原始 `status=running` 与 `wall_seconds=133.199`，表示人工中断，**不能解释为 completed、完整门禁结果或质量失败**。中断后已检查无 vLLM 推理进程和 GPU 计算进程。v3b 模型加载 31.864 秒、tokenizer 审计 1.016 秒；该冷启动时间不含在上述单次生成 wall 中。

串行 vLLM 比先前 reference kernel 更快，但在当前预冻结预算/上限下仍没有足够证据放行完整公开筛选。下一步需另行冻结批处理可行性协议；批处理吞吐不得与既有单请求经济门禁混用。不可据此宣称路由训练、独立测试或企业验收完成。

## 原始证据

- 冻结 v3 计划：`data/candidate-router-v1/public-screen-v3-feasibility/plan.json`，SHA-256 `b03a15eded167e1793612978fdbb67c827a59c7915c8eaeec0904f29a7cdf725`；v3b 差异单独记录在同目录 `native-sampler-addendum.json`。
- v3b 原始记录：`reports/evidence/public-screen-v3b-vllm-4b-native-sampler-feasibility-v1/feasibility.json`，SHA-256 `eb27c34261fa20f9ddc7ed9f7c73207e1c86e9862fba00bec7a5cf984a320773`。
- v3b 原始日志：`reports/evidence/public-screen-v3b-vllm-4b-native-sampler-v1.log`，SHA-256 `528b07ee519c0ee06510c6ded2991a73b845945d4c5e55aa357d363e222892c4`；前三次错误日志同在 `reports/evidence/`。
- 运行环境包版本：`reports/evidence/vllm-0.30.0-env-freeze.txt`，SHA-256 `8203f96d2033282f1230b2f1cf16b89a543f3d4b2e5839e8ff6fcd7bcce5fef4`。
- 四次 v3/v3b 记录及日志另备份于当前服务器 `/mnt/laya-enterprise-router-evidence/2026-09-30/`。`/mnt` 为该实例持久盘，但是否跨释放仍依赖租赁平台配置；本地副本才是可直接复核的保全证据。
