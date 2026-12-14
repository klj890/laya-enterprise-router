# 第 29 轮　实验记录与复算

[研究结论](weight-language-2026-12-12.md) · [方案](../docs/plans/2026-12-12-weight-language.md) · [分项表](weight-language-tables-2026-12-12.md) · [公式源码](mathematical-methods-r29.tex) · [原始证据](evidence/weight-language-2026-12-12)

## 数据边界与执行顺序

1. 2026-12-12，新加坡时间。先检查数据生成器、历史语料说明及[封存协议](evaluation-protocol-v3.json)。第 28 轮工作区的清单已固定，校验第 24–28 轮相关输入、既有结果和本地 run-3 的文件摘要。没有修改原语料、生产路由或权重，无云端运行。
2. 先写方案和[独立开发诊断集](../docs/plans/2026-12-12-weight-language-cases.json)，SHA-256 为 `27293d0efebce2351bbe743e180386e24234a95ff16d8b30b9437bb52bc17ca6`。每行按家族名、清晰时动作、标注依据、中文完整句、中文错字、口语乱序、中英混合、混合带错拼、缺少信息、混合缺参、严重错乱、补充历史排列。第九次输入为补充历史与第六次相同的缺参末句，两条用户消息按顺序传入。无历史时原生使用单条用户消息。研究方案使用任务向量、历史加任务的联合向量，无历史时 G 直接禁止背景分支。诊断统一计算所有分数。输入不带任何家族、条件、预期标签或标注理由。
3. 12 个新家族共 108 条，均为 AI 编写的模拟情况。每家族整体留作开发诊断，不进模型拟合，禁止将其改写回填训练。运行前检查新增表达与使用的旧拟合输入、旧主开发视图和相关材料的逐字重叠。不能由此排除所有同义关系。原始意图覆盖内部规则查询、实时工具和直接处理。前五种与历史补回的动作不变。第六至八种固定澄清，因缺少必要参数或无法可靠恢复指令。严重错乱没有真实发生率和多人一致性数据。名称、时间、具体输入数值只作合成任务的一部分。
4. [独立历史清点](../scripts/inventory_language_history.py)只读取原协议已见的 v1 test、早期 challenge 与 v2 test 三个诊断文件。它在本轮训练完成后单独执行，内容没有流入训练或计分。仅统计用户消息、原动作类别、原有理由以及匹配 `[A-Za-z]{2,}` 的词段和请求数。用字母数作初筛，复核词表、含英文的旧请求及语料构造规则。没有使用字符串匹配宣称能自动识别所有病句。v3 只核查生成规则，未打开正式测试和校准文件。合成开发回归的访问审计范围与本次独立清点分开。
5. [训练程序](../scripts/fit_weight_language.py)使用 Apple M3 Pro、宿主 MPS、PyTorch 2.11.0、两条 CPU 线程。编码器采用冻结 run-3 FP32，权重摘要 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9`。按 F07 掩码均值及 L2 归一化获得 768 维表示。线性读出使用 CPU FP64，F09、F10 保留 0.001 惩罚，动作顺序 retrieve、skip、clarify，取最大分数，未对分数作概率解释。沿用第 28 轮分区和任务清理。Q 按请求等权，Center 按模板均值等权，W 将旧请求权重分组键在拟合副本中替换为模板名，组内等分，每个模板总重为 1/27。未覆盖原始请求 ID。完整训练有 24 × 8 条覆盖材料与原长训练的 312、312、306 项。六折每折留出四个完整覆盖模板 32 项，在其余 23 个模板拟合。模板编号未作为输入。
6. 保留 G 原判断。T 使用 336 项旧训练投影，J 另用 144 项原始交叉训练对。Joint 以 108 条成对和三元旧训练行学习在联合视图中读出动作。输入 T 非负且有历史，再由 J 非负决定是否选用 Joint。本轮只改正文样本权重，背景读出一致。Q_Joint 和 Center_Joint 均逐一还原了上轮全部 1,422 个开发结果和六折统计。45/108 等新增诊断得分不影响方法或阈值。主假设按预先登记分开判定，无参数搜索。
7. [拟合记录](evidence/weight-language-2026-12-12/fit.json)包含模板频次、损失分解、每折分数、开发预测及时间。模型加载 3.098 秒，首次单行编码 0.349 秒，正文训练编码 5.969 秒，完整正文读出拟合与提取 0.031 秒，分流与背景拟合含编码 8.454 秒。以上分项未计入六折拟合，不是训练总时长。F91 以同一线性头计算未加惩罚的损失，Center 头的全行损失 0.092353，模板中心损失 0.060483，组内项 0.031870。W 相应为 0.085367、0.070540、0.014828。三个读出的等式残差绝对值均小于 $10^{-15}$。更低训练损失不保证澄清能力。
8. [语言推理](evidence/weight-language-2026-12-12/language-0.json)于 20:44:17 启动。按种子 2901 打乱 108 行，前 5 行先作配对预热。每个输入在同一进程交替决定原生或研究读出谁先跑，共 216 次热调用。原生保留原始模型类别和概率，研究端一次编码两条视图，共享给 Q、Center、W 与分流，保留全量分数。每次均等 MPS 同步。F92 仅在意义保持的条件下比较动作翻转和由对变错，缺参和恢复按成对成功单列。混合及混合带错拼的直接对照为查看分项后的补充解读。某些家族还改变了中英文数字或近义表达，不能把全部波动归因于拼写错误。
9. 单独记录两种失败。原生在工服家族出现检索、跳过、检索的变化，对应完整中文、混合命令和混合加错拼。混合输入没有稳定保持查询本厂规则的要求。W 的天气家族 9 次始终跳过，涵盖正确跳过与需要澄清的情况。全部家族的逐条件动作和未通过样例均保留。每种表达只有 12 条，其最近秩 P95 即最慢值。混合命令共用读出曾有一次约 393 ms，不能从这一点断言混用语言会造成固定减速。

## 性能验证

[计时程序](../scripts/time_weight_language.py)将同一组 W、T、J、Joint 权重保存在临时目录，按文件摘要核验并由 6 个独立进程逐次加载。各进程共享同一 72 道原题投影、336 个子任务。每题 2、4、8 项各 24 题。同批不混合不同请求。所有输入字段均已清理，测量包含分词、编码、读出、选路和 MPS 同步，排除上游拆题和清理、文件 I/O 与后端执行。无跨请求向量缓存。按 F93 计编码序列及调用数。权重和调度是独立因素，所有速度行均使用 W。

|顺序|开始时间|原始记录|
|---|---|---|
|1|20:44:34|[逐项串行 1](evidence/weight-language-2026-12-12/serial-0.json)|
|2|20:45:10|[整题合批 1](evidence/weight-language-2026-12-12/eager-0.json)|
|3|20:45:39|[按需 1](evidence/weight-language-2026-12-12/lazy-0.json)|
|4|20:46:08|[按需 2](evidence/weight-language-2026-12-12/lazy-1.json)|
|5|20:46:21|[整题合批 2](evidence/weight-language-2026-12-12/eager-1.json)|
|6|20:46:37|[逐项串行 2](evidence/weight-language-2026-12-12/serial-1.json)|

加载 2.35–2.72 秒，首个 2 项题单独记录，按需首遍首次为 645.23 ms、第二遍为 252.24 ms。进程重启无法保证系统文件缓存或内核编译缓存清空。首次加四道预热题后按种子 2801、2802 打乱整题执行次序。第一遍再用种子 2803 独立打乱 336 个单项。单项时逐项和合批均一次双视图计算，观测差异含运行时波动。按需第一步有 141 项符合使用联合编码条件，最终 75 项通过 G。每道题均需至少一个联合输入。按需节约了序列数，但整题前向比合批多 72 次。按 F89 以每次真实调用时间求最近秩和吞吐，不将批量吞吐倒数当单项延迟。驱动分配在调用后采样，含热身，可能遗漏瞬时峰值。macOS RSS 为进程峰值，统一内存口径不能相加。未测消费级独显，无云端资源或外部 API 费用。

## 复算

[检查结果](evidence/weight-language-2026-12-12/checks.json)发现 480 项，排除直接读取封存文件的 27 项，开发测试 453 项通过，审计拦截为空。按批量评分核对 6 × 336 个整题内动作及 3 × 336 个单项动作，同时核对分流，差异均为 0。主结果、表格和公式逐字节复算一致。没有编译论文版面。

从项目目录运行。原 run-3 文件用于摘要校验。下面的复算使用已有分数，不重新读取历史 test 或 challenge。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.venv/bin/python
y=reports/evidence/weight-language-2026-12-12
set -e
out=$(mktemp -d)
$p scripts/audit_weight_language.py "$y" "$out/results.json"
cmp "$y/results.json" "$out/results.json"
$p scripts/tabulate_weight_language.py "$y" "$out/tables.md"
cmp reports/weight-language-tables-2026-12-12.md "$out/tables.md"
$p scripts/export_language_equations.py "$out/equations.tex"
cmp reports/mathematical-methods-r29.tex "$out/equations.tex"
echo identical
$p scripts/verify_research_development.py --output "$out/checks.json"
```

重新运行模型时使用宿主 MPS，输出到空目录，计时不要求与原记录逐字节一致。历史清点脚本只在单独复核已见诊断时运行，未纳入以下实验链。

```bash
d=$(mktemp -d)
y=$(mktemp -d)
$p scripts/fit_weight_language.py "$y/fit.json" "$d"
set -e
for arm in language serial eager lazy; do $p scripts/time_weight_language.py "$y" "$d" "$arm" 0; done
for arm in lazy eager serial; do $p scripts/time_weight_language.py "$y" "$d" "$arm" 1; done
$p scripts/audit_weight_language.py "$y" "$y/results.json"
$p scripts/tabulate_weight_language.py "$y" "$y/tables.md"
```
