# 第 63–72 轮　执行日志与复算

2026-12-13，新加坡时间。[主报告](r63-r72-assertion.md) · [实验设计](../docs/plans/r63-r72-assertion.md) · [补充诊断](../docs/plans/r71-cue.md) · [结果表](r72-tables.md) · [公式](mathematical-methods-r63-r72.tex) · [归档清单](evidence/r63-r72-manifest.json)

## 复算现有证据

在项目根目录执行。使用现有 .venv，不需要 GPU、重训或下载模型。建议用副本，派生汇总文件会重新写入。脚本按原始四类概率还原三路和执行细分。既有 R52、R62 数据和脚本参与历史核对，保持其相对路径。不得以新结果替换原始封存分区。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p="$PWD/.venv/bin/python"
$p scripts/verify_rule_validity.py
$p scripts/verify_dual_laya.py
$p scripts/verify_evidence_cycle.py
$p scripts/verify_assertion_cycle.py
$p scripts/r72_ink.py --check
$p scripts/r72_orbit.py --check
$p scripts/r71_score.py
$p scripts/r71_audit.py
$p scripts/r72_tables.py
$p scripts/verify_assertion_cycle.py
$p -m unittest discover -s tests -p test_assertion_cycle.py
```

`r71_score.py` 重算四种材料、语言及压力回归、配对、分位数与错误首例。`r71_audit.py` 独立用四个概率的比较式复核主终点、精确检验和旧八项计数，另查盲核、计时、特征消融的工具计数及未触发样本的动作不变性。`r72_tables.py` 重建三因素效应和附表。上列复算从已归档消融结果抽检，不重新编码。若要完整重建 `cue.json`，先按 R52 复现记录还原旧工作区 train.json，再执行 `$p scripts/r71_cue.py`。

## 实施顺序与条件

1. **10:48–10:50，计划与隔离。** 核验宿主 MPS 可用，Apple M3 Pro 18 GB，Torch 2.11.0，FP32。项目环境沿用 Laya 0.3.21，研究进程以前置路径引入独立的 0.6.0 及 vegaml 0.20.8。编码器来自原 run-3，SHA-256 由 `r48_reader.py` 检查。未调用云服务和正式测试。计划先于训练锁定，两位独立 AI 作者不接触成绩、已有数据或模型代码，仅按新接口创作。
2. **10:50–10:51，拟合。** [拟合前哈希](evidence/r72/design.json)固定计划、特征、训练实现及旧证据索引。`r67_fit.py` 检查 R48 输入和缓存哈希，取训练内 fit 的 64 个关联组。3,840 项覆盖四格 768、单项 1,024、八项原文 1,024、八项补全 1,024。按每层原分组编号打乱的两套补充顺序 6801、6802，原顺序标为 0。每层取前 2 或 4 组，全集 8 组不重复。
3. **构造。** D 对系统单项及八项有效问题各删其唯一分配段，共 256。M 对适用四格的两个对角输入做目录无值以及目录加有效原文，共 512。N 对单项及八项加入档案柜旁注，共 256。R 固定为适用四格加明确误录撤销 256 项。衍生项使用单独请求号但继承原关联组，开关关闭时同位置重复原始输入。全关执行标签计数依次为 1,718/2,378/384/640，全开为 2,230/1,866/384/640，顺序 retrieve/direct/live_tool/clarify。标签比例仍会随开关改变，M 也包含带真答案的正例，无法单独归因某一个负样本。训练未引入新确认题。
4. **优化。** 按 F146、F147、F166–169。以问题向量及重复 16 次的文本特征为输入，按拟合均值和标准差缩放，近常量维分母取 1。32 隐单元 GELU 条件链依次判断澄清、工具、直接。AdamW，0.001，衰减 0.01，批 128，240 步，种子 42/17/73。全量八组合 × 三种子 24 个头，三种附加特征臂 × 三种子 9 个，六种缩小训练臂 × 三种子 18 个，共 51。每个头的 [240 步损失与配置](evidence/r72/fit.json)可查。主头首末各 40 步均值 0.4915→0.0269，拟合约 0.149 秒，51 个头累计约 7.59 秒，均不含特征构建、加载和保存。附加 15 条路径复用 R62 旧权重。
5. **10:52–10:53，独立语料与盲核。** [Ink](evidence/r72/Ink.jsonl) 和 [Orbit](evidence/r72/Orbit.jsonl) 各 48 族，生成器排他冻结并逐字节比对。`r64_panel.py prepare` 编制每族 2 种表达 × 4 个状态 × 3 种索引，加互补完整、反序、两种单独片段、两种撤销位置各 1，共 30 项。另取 R62 的 2/4/8 项、假变化、指代恢复、逆序、有效段删除和索引变体，合计 4,992 项，含旧近词删段重建。R29 语言 108、R46 压力 64。主问 384 条按种子 6407 随机打乱，仅将问题和背景交给第三位 AI。盲核返回 [独立编码](evidence/r72/second.json) 后再运行 seal，[推理前锁定](evidence/r72/lock.json)覆盖输入、拟合记录、标注和执行代码。盲核者提出编号 108、157、253、321、357、362 的措辞边界，以及 23、237、342 的当班分配究竟是制度还是实时查询。按原标注计分，另列按族排除的敏感性。
6. **10:53–10:54，离线编码。** `r69_infer.py` 对 1,120 个不同问题按长度排序合批，批大小 16，最大 39 tokens，无截断。加载 3.840 秒，最短首条 241.54 ms，去重编码 4.339 秒，首条与合批方向余弦约为 1。只有问题进入编码器，历史使用独立计算的字符信号。推理 66×8,044=530,904 个四类概率向量，[哈希与设备](evidence/r72/infer.json)。新旧模型执行均先合并中间两类再分流，未搜索温度或阈值。旧三个种子在可对齐的历史回归上动作变化均为零。
7. **计时。** `r70_time.py` 另启进程，常驻一个读取器。每来源每领域前 3 族的原问四状态共 96 个单项；二、四、八项从旧 R62 固定样本各取 16。每遍统一顺序，种子 7001–7003，路径轮换 old/new、new/old、old/new。首题和另四次预热各自留痕。热计时包含真实拆分、分词、MPS 编码、无跨请求缓存的信号提取、CPU 分类、动作合并与同步，不含加载、网络、检索、工具执行、生成。CPU 设 2 线程。按 F155 将分母改为各档实际 n，单项最近秩第 48/92/96，其他第 8/16/16。MPS 当前分配与驱动分配各组结束最大采样 1.20/1.27 GiB，并非连续峰值。共享 RSS 高水位 3.15 GiB。[原始轨迹](evidence/r72/timing.json)
8. **10:54–10:58，统计和附加诊断。** 主统计先独立复算，再针对工具误判新增时间信号消融。第一次敏感性检查在循环末误用了最后一组的空索引，分母显示为 0。改为两个答案类型集合的并集减去 7 族后得 89，主计数与概率文件不变。`r71_cue.py --infer` 仅置零时间布尔位，不重训。共 1,152 项 × 2 个模型 × 3 个种子 × 开关两态=13,824 条向量，重新编码原状态的动作差异为零。含主分析共 544,728 条向量，独立样本量仍为 96 族。[审计](evidence/r72/audit.json) · [消融](evidence/r72/cue.json)
9. **回归与复算。** `verify_research_development.py` 发现 557 个测试，排除 27 个会打开保留分区的用例，530 项全部通过，含本轮新增 8 项。未发现受保护数据访问。[分区保护测试](evidence/r72/checks.json)记录每项排除原因所属范围。路线只涉及研究脚本，没有修改运行时、API 或导出模型。

## 独立副本重训

需要保留原 run-3、R47 工作区 B-train.npz 和 train.json、R62 的 plus-8 三个权重、R47 隔离依赖，参见[上一周期复现](r53-r62-reproduction.md)。先执行上文环境设置。以下会重写工作副本的派生记录，运行时间变化会使原清单不再适用。若原始盲核包哈希变化，旧 second.json 不能沿用。不得用修改封存文件的方式让校验通过。

```sh
export RUN3="$PWD/checkpoints/run-3"
export PYTHONPATH="$PWD/checkpoints/r47/lib:$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p checkpoints/r72
(cd checkpoints/r72 && "$p" ../../scripts/r67_fit.py)
"$p" scripts/r64_panel.py prepare
"$p" scripts/r64_panel.py seal
(cd checkpoints/r72 && "$p" ../../scripts/r69_infer.py)
(cd checkpoints/r72 && "$p" ../../scripts/r70_time.py)
"$p" scripts/r71_score.py
(cd checkpoints/r72 && "$p" ../../scripts/r71_cue.py --infer)
"$p" scripts/r71_audit.py
"$p" scripts/r72_tables.py
```
