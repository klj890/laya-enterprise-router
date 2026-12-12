# paired-screen-next-v1：4B/9B 公开开发集配对质量

日期：2026-09-30。结论：**9B 真实推理 120/120 完成，双模型 oracle 81/120，未达到预注册的 96/120 公开开发筛选门槛；不得据此启动正式路由训练。** 本轮是针对旧 v5b 合成 watchdog 外推失败的显式新协议，不改判 v4b 或 v5b 原结论。

## 环境和执行边界

- 实例 `px-cloud2.matpool.com:29515`，单张 NVIDIA A100-PCIE-40GB；Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 四权重 SHA-256 逐字节校验；BF16、vLLM 0.30.0、PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 5.17.0、原生采样器、greedy、non-thinking、batch8。
- 同一120条公开 `screening_dev` 题目、每题原 output cap、原15批、原 checker；4B直接从 v4b 不可变响应评分重放。9B仅一次完整尝试，含预检/加载/推理/评分的总硬截止900秒，每批实际硬截止300秒，零重试。没有付费 LLM API 调用。
- 新租赁实例最初缺 vLLM，但两模型固定权重共约27GB仍保留在根盘缓存；恢复 vLLM0.30.0 与公开评估依赖后未重新下载权重。远端无 `laya` 且为 Python3.12，全仓 unittest 有1项无关的 `ModuleNotFoundError: laya`；远端本协议定向8/8、本地项目 `.venv` 全仓224/224 通过。不能把远端全仓报告为通过。
- 用户给本轮从约03:02 UTC起整机最多3小时，平台不支持自动释放；本报告不把脚本wall计作租赁账单或人民币成本，单价仍未知。

## 原始结果

9B完成15/15批、120/120条，程序总 wall **277.377秒**，严格通过68、严格不匹配29、输出预算耗尽23；最大实测单批约37.1秒，未碰300秒硬截止。4B旧配置严格通过67、严格不匹配31、输出预算耗尽22。`length` 是固定cap配置未完成，不能解释为更高cap下模型语义错误。

| 4B / 9B | 9B严格通过 | 9B未严格通过 | 合计 |
|---|---:|---:|---:|
| 4B严格通过 | 54 | 13 | 67 |
| 4B未严格通过 | 14 | 39 | 53 |
| 合计 | 68 | 52 | 120 |

双模型 oracle =81/120；相比最佳单模型68/120增益13；4B独有13、9B独有14，独有成功跨 IFEval/GSM8K/BBH 三来源。预设四项门槛中，增益≥12、双方独有≥6、跨≥2来源均满足，**oracle≥96/120 不满足**。因此不能从这批公开结果推出目标业务质量足够，也不能把这120条反复使用的开发题改作独立测试或训练 checkpoint 选择依据。价格仍为 `null`，批处理wall不代表在线请求成本/时延。

按来源的配对成功（共同通过 / 4B独有 / 9B独有 / 共同未通过）：IFEval `27/4/5/4`，GSM8K `18/3/3/16`，BBH `9/6/6/19`。GSM8K和BBH共同未通过较多，需要后续区分cap耗尽、真实推理错误及验证器边界；此开发诊断不改变冻结评分。

共同未通过的39题中，18题是两模型都在固定cap处截断（GSM8K16、IFEval2），20题是两模型均完整生成却严格不匹配（BBH18、IFEval2），另1题是4B截断而9B严格不匹配。前者说明本轮预算配置不足，不能据此断言更高cap的语义能力；后者提示同系列4B/9B候选在部分任务上同时失效，仍需新的候选/题目/评分器诊断。任何提高cap或更换候选都须独立版本和新预算，不能修改本轮结果。

## 回放和归档

远端先按冻结计划重算数据、代码与旧证据，执行后用两模型原始响应重放全部官方/冻结评分；本地下载再独立重放，得到同一 `completed/120/68/277.377`。本轮证据保存在：

- 本地 `reports/evidence/paired-screen-next-v1/run/`（`plan.json`、`run.json`、`outcomes.jsonl`）；
- 远端持久盘 `/mnt/laya-enterprise-router-evidence/paired-screen-next-v1-9b-quality/`。

完整执行日志也已下载为本地 `reports/evidence/paired-screen-next-v1/9b-execution.log`（SHA-256 `d60412b139d2861972f6108993871f2d6d5fd6d9ea535935356d8bfcf7fa1d69`）。

本地三文件 SHA-256：`plan.json` `202c29eb36e7935903a19066c3c06fdc303ca10e4a8dc80e06c7a7bac1e1e687`，`run.json` `eac3c0d3488aef86753459c10aa78a3ea1d3e31d92931bad5c9c808d8a7709c6`，`outcomes.jsonl` `65cd92c61509ec08ea4ac80df5505503e21a92aa98d5207625de7a1589a17aee`。日志亦在远端持久盘 `/mnt/laya-enterprise-router-evidence/runtime-20260930/paired-screen-next-v1-9b.log`。

下一步仅可执行另行冻结的12题、双模型串行时延小面板，条件是质量证据完整重放且继续满足整机3小时预算。即使时延面板完成，也不能据此宣称线上SLA或经济收益；正式训练还需新分组隔离的300请求×4候选结果矩阵和完整独立验证。
