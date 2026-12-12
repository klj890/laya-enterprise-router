# public-screen-v1 公开开发筛选集准备记录

日期：2026-09-29  
状态：数据与验证器已冻结；尚未运行候选模型，`outcome_count=0`、`execution_ready=false`、`training_ready=false`

## 目的与边界

本阶段用公开、可自动核验的任务检查 Qwen3.5-4B 与 Qwen3.5-9B 是否存在可供路由利用的质量—计算差异。全部样本标记为 `screening_dev`，只能用于可行性筛选，不能作为训练集、独立测试集、企业验收集或生产证据。公开题可能已进入候选模型预训练语料，污染状态未知；英语公开任务也不能证明中文企业请求效果。

没有连接 GPU、运行模型、调用付费 API，也没有打开 test/validation/calibration 请求文件。本轮仅在本机生成、审计和冻结数据。候选池的 provenance 是混合分区文件：构建器会对整文件计算 hash，但只解析与 353 条 train IFEval 请求匹配的记录；因此准确边界是 held-out 正文未被解析或用于筛选，而不是声称从未读取过其文件字节。

## 数据构成

共 120 条，120 个唯一 family：

| 来源 | 数量 | 固定分层 |
|---|---:|---|
| IFEval | 40 | 1 条约束 14；2 条约束 13；至少 3 条约束 13 |
| GSM8K | 40 | 仅上游 train；按显式计算步骤排序的四分位各 10 |
| BBH | 40 | logical deduction 20、tracking shuffled objects 20；每类 3/5/7 objects 为 7/7/6 |

抽样排序键为 `sha256("public-screen-v1|20260929|source_id|family_id")`，配额不足即失败，不跨层借样。IFEval 只使用现有候选池 `requests/train.jsonl` 中的记录及其 provenance；GSM8K 不读取 test；BBH 只读取六个固定任务文件。BBH family 先按基础谜题/交换序列归并，避免同一题的不同问法跨入多条样本。

IFEval 排除了 response-language 20 条、依赖外部 punkt 资源的 sentence checker 33 条、随机或其他不支持 checker 11 条、明显超过本轮输出预算的下界 6 条。完整 family 去重产生 690 条排除记录；排除数量不是模型失败数。

## 核验方法

- IFEval：复制并锁定上游官方 strict checker 源码，按 prompt-level 全约束通过判定；不把请求包装成 JSON。
- GSM8K：回答最后一行必须严格为 `#### <number>`，使用 Decimal/Fraction 规范化，拒绝 NaN、无穷、科学计数和多重终答。
- BBH：只接受单个精确选项标签，例如 `(A)`。
- 标准答案与来源原文仅保存在 rubric/verifier sidecar，不进入模型 prompt。
- 审计拒绝 symlink、额外或缺失文件、重复 JSON key、非有限 JSON、文件/协议/schema/checker/source/hash 漂移。

官方 checker 的独立 Python 依赖另存于 `requirements-public-eval.lock.txt`，没有改变模型训练环境锁文件。

## 来源锁定与许可证

| 来源 | 固定 commit | 本轮用途 |
|---|---|---|
| google-research / IFEval | `d36068b845da4c2b24927fee2cea1e6ef98dadda` | train 来源的约束指令与官方 strict checker |
| openai / grade-school-math | `3101c7d5072418e28b9008a6636bde82a006892c` | train 数学题 |
| BIG-Bench-Hard | `9ee07bd481feebf959a6b59d61ea57bdcf30964d` | 六个固定逻辑任务文件 |

三个上游 LICENSE 均复制进冻结目录，且纳入 manifest hash。IFEval 按 Apache-2.0 记录；GSM8K 和 BBH 按 MIT 记录。

## 冻结证据

- manifest：`a46b4d9449029eb12ac153b0e2a4b159949160eb4561600b3716135391fc723b`
- protocol：`997146f4aed1f6a7f16404783f606ad3df0be154ebb8ca783989e00488e33421`
- requests：`32d1223a20c06d3eabd156237ae4a094f93a5073eb66309f53b320e8d966c4c6`
- verifiers：`216272047089dfc52a122ed76d3c268607960b1260b4b35da8b887b20e3d102c`
- public-eval dependency lock：`69258299d08022155894e437797a92806c1ac14455ca1e73225c3c854e20ae31`

focused unittest 6/6 通过，覆盖确定性字节重建、配额与 family、禁读分区陷阱、答案隔离、官方 IFEval checker 正反例、严格解析和十一类攻击。独立审计首次发现并复现了三类 manifest 重哈希绕过；正式冻结前已要求精确工件集合、完整 schema hash 键集并固定空 `__init__.py` hash，回归测试均已覆盖。

修复后独立验证重新计算了配额、family、GSM 四分位、BBH 基础题归并与抽样排名，80/80 GSM/BBH 选择一致；40 条 IFEval 在禁用随机函数后双次评分一致。三个来源 commit、LICENSE 原始字节、全部工件 hash 和十项依赖版本一致。全量 unittest 164/164、compileall、`git diff --check` 均通过，仅出现既有 Starlette 弃用警告；当前无未解决 P1/P2。

## 下一阶段的预注册执行协议

只有在独立数据审计通过后才允许重新开 GPU。两候选采用相同固定权重、BF16、greedy、non-thinking、单卡串行、零重试；IFEval `max_new_tokens=1024`，GSM8K/BBH 为 256，输入上限 4096。单请求上限 30 秒、单模型 900 秒、总计 1800 秒。先完成 4B 的 120 条，再按冻结门槛决定是否运行 9B。

结果同时看两条轨道：

1. 质量互补：完整配对 120/120、无 scorer error，oracle 至少 96/120、比最佳单候选至少多 12 条、两候选各自独有成功至少 6 条，且差异跨至少两个来源。
2. 经济路由：9B 至少 96/120、4B 至少 36/120、仅 9B 成功至少 12 条；使用实测常驻逐请求时延计算的全信息 oracle 在保持 9B 成功集合时至少节省 10%，可降级任务跨至少两个来源。

经济轨道通过也只允许扩展矩阵和训练轻量 baseline；它不证明线上多模型常驻、切换、排队或真实账单已经节省。

## GPU 执行器冻结

数据门禁通过后，另建 `data/candidate-router-v1/public-screen-execution-v1/4b-plan.json`；没有向精确工件集合的 `public-screen-v1` 目录追加文件。4B runner 与计划现已冻结：

- runner：`59aa8e49e5f73c786e4eaec2941ffad681905c97760200236284a4226338e9ee`
- 4B plan：`8cf26502ea463226245d2f1fe3d8acdf968befbfea6456ff6b07b4d9e4a05b5d`
- runner tests：`1ace4e43468d1afe5b620d6ce85158deb2fc02ccd0d5b4bb21ea87af8f51ec43`

执行器以父进程强制单请求、单模型和总 wall deadline；worker 异常、OOM、timeout、truncation 与 scorer error 分开记录，零重试。标准 Hugging Face snapshot 到同一模型 cache `blobs` 的软链接可用，但越界/断链被拒绝；四个模型身份文件必须匹配既有 bridge 真实证据中的固定 hash。

9B plan 不会预先生成。只有4B完整执行120条、所有失败均为严格答案不匹配、通过数在36至114、至少6条失败且横跨至少两个来源，才允许从完整4B证据生成9B plan；生成时重评分并锁定 `plan.json`、`run.json`、`outcomes.jsonl`。经济轨道必须恰有1个冷请求和119个配对 warm 请求，并只用有限、正值、实测的常驻完成时延。

runner focused unittest 16/16 通过。独立审查发现并推动修复：119 warm 数量绕过、4B证据字段绑定不足、标准 HF cache 软链接误拒、模型身份未固定、`process.start()` 失败未完整收口，以及两个攻击测试误缩进未执行。修复后独立 CPU 模拟完整执行120条并通过真实评分器复算、4B证据加载和9B门槛绑定；额外文件、非规范计划和前置证据hash变化均被拒绝。全量 unittest 180/180、compileall 和 `git diff --check` 通过，当前无未解决 P1/P2。

计时边界必须保持：warm 完成时延包含生成、CUDA 同步和解码；分词在预检阶段完成，H2D、评分、模型加载、切换、排队和网络不进入经济计算。CPU 模拟没有验证真实 CUDA deadline。真实GPU执行前，数据集自身仍保持 `execution_ready=false` 和 `outcome_count=0`，这表示尚无候选结果，而不是执行器未准备。
