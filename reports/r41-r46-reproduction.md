# 第 41–46 轮复现与证据索引

[研究结论](r41-r46-rule-validity.md) · [预登记](../docs/plans/r41-execution.md) · [研究假设与统计条件](../docs/plans/r41-r46-rule-validity.md) · [训练封存](evidence/r41/lock.json) · [开发封存](evidence/r42/lock.json) · [确认封存](evidence/r46/lock.json) · [研究文件清单](evidence/r41-r46-manifest.json)

## 已有结果的只读检查

在项目根目录执行。首段只核对版本和原始记录，不需要下载模型。第二段依赖本机已有的研究权重，检查冻结方案和可复现性。校验不接触 v3 保留分区。复核代码中的相对路径以本仓库为准。

```sh
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
$p scripts/plan_rule_validity.py | cmp - docs/plans/r41-r46-power.json
$p scripts/r41_train.py check
$p scripts/r42_source_dev.py --check
$p scripts/r46_source_a.py --check
$p scripts/r46_source_b.py --check
$p -c 'import hashlib,json,pathlib; m=json.load(open("reports/evidence/r41-r46-manifest.json")); assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in m.items()); print(len(m))'
$p -c 'from r46_lock import verify; verify()'
$p -m unittest discover -s tests -p test_rule_validity_r46.py
```

确认锁 SHA-256 为 `c96640c4473ce7b6614abeb28fc7b525e43996cca515c097a2a4841cb6daf22c`。源 A 为 `a815701a7d12242eebd234bcd3326d08476dcbeab09e2e5bf868a9d241dcfcbf`，源 B 为 `9fc052c2bcfbaa93de2cc70f4caec360a91e4a04425b57519e082b4d86e793d6`。核查机器为 MacBook Pro M3 Pro、18 GB 统一内存，macOS 27.2.1 arm64，项目 .venv，PyTorch 2.11.0，编码器宿主 MPS FP32，读出训练 CPU FP32 双线程。单段相似度来自归一化 FP32 编码，S 的逻辑回归推理用 NumPy 默认双精度计算小型特征点积。未启用网络推理、云 GPU、生产数据或自动任务。

## 如何定位一条错误

1. [错误及复算](evidence/r46/quality-audit.json) 中 `errors` 保存各方法、各因子遇到的第一条失败，含原文、段号、选择、概率和标注。`system` 按错误因素估算只修一类的上界。另见[争议位置边界](evidence/r46/dispute-bounds.json)及[压力层与误跳](evidence/r46/risk-slices.json)。
2. [A 请求](evidence/r46/A-requests.json) 和 [B 请求](evidence/r46/B-requests.json) 按数组顺序展开每个 tasks。行 ID 为请求 ID 加 # 和零基问题下标。每个请求包含来源、分区、家族、领域、片段、问题、动作去向、理由和可接受集合。实际发送给模型的只有问题和按策略选出的材料。`display` 可重构原消息，`flatten` 给出数组顺序。
3. [A 概率](evidence/r46/A-prob.npz) · [B 概率](evidence/r46/B-prob.npz) · [开发概率](evidence/r44/dev-prob.npz)。键例 `F-M42`。新读出按 retrieve、direct、live_tool、clarify，旧 C 按 retrieve、skip、clarify。对四类先比较第 1、2+3、4 列，再在跳过内选择第 2 或 3 列。主终点要求直接作答，工具误判也算错。不得直接用四类 argmax 替代。
4. [训练折外](evidence/r43/fit.json) · [开发逐族](evidence/r44/dev-families.json) · [A 逐族](evidence/r46/A-families.json) · [B 逐族](evidence/r46/B-families.json) · [配对与 F134](evidence/r46/comparisons.json)。F134 数组依次为选段、判断、交互、总变化，单位为相同分母的命中数。wrong_skip 每族记录三项检索中的误跳比例，统计中 candidate/reference 是这些比例的和，需除以族数得到均值。压力任务另计。
5. 原始热测文件按 `{LA,SM}-reuse-{0,1,2}.json` 命名，存每请求顺序、拆分跨度、依赖、冷暖、概率、动作、token、合并结果和失败原因。[时延审计](evidence/r46/timing-audit.json)与[最坏遍次](evidence/r46/latency-summary.json)可定位差异。监测的是实际本地路由代码，未计网络、真实检索或回答生成。

## 执行流水和失败恢复

以下是本次命令的依赖顺序，**仅用于新的隔离复现实验目录**。已封存文件不覆盖。新跑的时间戳、机器路径与计时摘要本来就会不同，必须另立清单。历史 R42 清单含本机绝对路径，跨机复制时按原仓库根替换定位，保持旧记录不动。既有 v3 基础数据、前 40 轮开发档案、run-3 和 R37 读出，以及已有公开代理缓存 `/private/tmp/r32_public_eval.jsonl` 需要分别满足原始 SHA。原始代理复现见[来源说明](r32-public.md)。研究权重与大向量留在本地忽略目录 `checkpoints/r41-research`。初始 macOS 卷上 A/M 的实际目录条目可能为小写，跨区分大小写系统复制须按 fit.json 哈希映射到对应大小写。小写无监督臂已独立命名 plain-a 与 plain-m。

- **R41。** 依次运行 `r41_train.py pilot`、`r41_cases.py pilot`、`r42_vectors.py pilot` 核对投影，再运行 `r41_train.py freeze` 与 `r41_cases.py train`。先锁执行文件、数据、输入和审计哈希再做 `r42_vectors.py train`。从试作到全量无按模型输出修题。执行登记与作者契约在取数前确定。
- **编写与复核。** 三位隔离作者分别用 `r42_source_dev.py`、`r46_source_a.py`、`r46_source_b.py` 的 `--freeze` 和 `--check`，按 dev、A、B 顺序运行 `r41_cases.py`。`r41_blind.py pack pilot train dev A B` 只输出匿名历史、问题和乱序编号。复核脚本依次为 `r41_second_read.py`、`r46_second_a.py`、`r46_second_b.py`，然后 `r41_blind.py score pilot train dev A B`。其中一位复核者利用相同问题的成对文本定位条件，复核可能高估单独判读能力。复核脚本只能重放当时的规则，不产生新的独立标注。
- **R42–44。** 锁开发输入和程序后运行 `r42_vectors.py dev`、`r42_mechanism.py`、`r43_heads.py`、`r44_selector.py train dev`、`r43_evaluate.py dev` 与 `r44_public.py`。R43 首次读回出现大小写碰撞，[原程序](evidence/r43/original-heads.txt)与 `r43_recover.py` 记录现场与恢复。新跑直接用已修正脚本，不重复故障恢复。
- **R45。** 先按开发结果检查 F136，再让 `r45_latency.py dev` 依次接 `LA eager 0`、`SM eager 0`、`LA reuse 0`、`SM reuse 0`。各次都启动新 Python 进程。无组通过整题预算，未追加复判。
- **R46。** `r46_lock.py` 在编码前锁两源和研究对照。先运行 `r42_vectors.py A B`、`r44_selector.py A B`、`r43_evaluate.py A B` 与 `r46_stats.py`。计时按下列六次调用顺序，不能并行。开发测试、语言探针和部分离线编码有时间重合，编码耗时只作为成本日志。全量串行计时开始前，这些任务均已结束。

```sh
$p scripts/r45_latency.py confirm LA reuse 0
$p scripts/r45_latency.py confirm SM reuse 0
$p scripts/r45_latency.py confirm SM reuse 1
$p scripts/r45_latency.py confirm LA reuse 1
$p scripts/r45_latency.py confirm LA reuse 2
$p scripts/r45_latency.py confirm SM reuse 2
```

- **事后诊断与审核。** `audit_rule_language.py` 回放 108 个旧探针。`audit_rule_validity.py quality` 由原始概率重算双侧、不同宽度逐项及整题、错项分布与上界。`audit_rule_disputes.py` 计算争议槽位边界。`audit_rule_validity.py timing` 核对时序、分位数和离在线差异。`tabulate_rule_validity.py quality`、`tabulate_rule_validity.py timing` 生成两份附表。`verify_research_development.py --output reports/evidence/r46/checks.json` 使用文件访问保护运行开发测试。[完整检查结果](evidence/r46/checks.json)包含排除项，未声称执行冻结测试。

