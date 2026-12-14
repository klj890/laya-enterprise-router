# 第 25 轮　干预实验操作与核验

[实验结果](decision-diagnostics-2026-12-12.md) · [分项表格](decision-diagnostics-tables-2026-12-12.md) · [事前方案](../docs/plans/2026-12-12-decision-diagnostics.md) · [补充对照](../docs/plans/2026-12-12-decision-diagnostics-control.md) · [原始证据](evidence/decision-diagnostics-2026-12-12)

## 数据、变换和计分

本轮从 `d9b0b48` 的第 24 轮归档开始。先读了旧成绩与错误，使用的都是已知合成开发数据，不能称为盲测。既有的短 240、原长 370、绑定 384、自由对话 64、独立长 336、直接长 28、C 32、N 64，共 1,518 条。原长、独立长、直接长均为已投影子项。未改动默认模型、原 schema、温度、标签或划分。没有生成训练样本，也没有用这批结果调参。

1. 本地 [构造程序](../scripts/build_decision_diagnostics.py)核对第 24 轮清单、输入及映射文件的摘要。完整输入不去重。只看任务 Q 时，投影行按原字段 `projection_components.task` 取文字，其余只取末轮用户文字，均保留消息容器。只保留汉字会同时移除英文、数字、标点和空格。遮盖汉字会同时保留长度、英文和专用代码，残留信息可能有语义。两种破坏都不等价于对自然分布的严格随机实验。
2. C 8 家族各含“已选/未选”与“材料足/不足”四种组合。N 8 家族各有 8 种变体，含两个对象各自的现行规定、始终保留的旧版和未选对象。独立长每个家族改变焦点所需证据，固定锚点，共 24 组三联。判对象 B 的分母为 32+64+72，材料 S 在对象明确时的分母为 16+56+48。无选中对象的 48 行仍向模型提问 S，避免用金标决定调用路径。S 在这些行没有单独评价的真值，组合按 B 的预测决定是否采用 S。
3. 另外，N 询问选中对象、对象 a 和 b 各自是否有有效规定。将模型所选对象用作查找键。单句时只出示旧材料里的一个完整规则段，16 个现行和 8 个撤销。对象名称来自同一合成家族的候选清单，问题明确提供名称，单句与分解问题都包含额外提示，不能当作原模型的内部状态。固定反转诊断题选项，仍按语义键读取概率。常规二选一先是后否，对象题按 a、b、未知，反序依次倒置。原三路题固定 retrieve、skip、clarify。按原顺序取最大概率，平手取靠前者。
4. [本地映射](evidence/decision-diagnostics-2026-12-12/local-map.json)含 5,360 个观测位，含 1,518 个完整输入、1,518 个 Q、两组各 610 个字符干预、两序共 1,104 个分项判断。后四类按状态和问题的完整序列化去重，随机种子 20261212。总计 4,499 次实际热调用。相同干预可能对应不同原标签，每一行都映射回原分母，计时不重复累加。云端只收到 `requests.json` 和[推理脚本](../scripts/run_decision_diagnostics.py)。[登记的 SHA-256](evidence/decision-diagnostics-2026-12-12/design.json)记录构造程序、原清单、方案和映射。
5. 对每个面板计算 F73 的准确率、配对增减和动作保持。原始金标只用于回答“删掉这部分信息后还能复现多少原标签”。缺失背景的自然合理动作可能已经变化。F74 组合中，B 非唯一时先澄清，否则材料已经足够就跳过，缺资料时检索。N 的规则向量与选中对象分别推断。F75 分开替换各判断为真值，观察哪个环节限制结果。只做诊断，不能发布这些借真值的分数。F27b 使用项目原有家族聚类重采样，抽取 10,000 次，固定种子 20260928，线性插值双侧 95% 描述区间。少于 30 家族或退化不报。反复查看、重复输入和多重对照的影响未消除。
6. 追加的 F76 单独记录。仅用项目自己的 1,200 条短训练与 930 个原长训练子项作参照。标点匹配和汉字三元组最近邻未用 d3 概率或开发标签拟合。短、原长及独立长均未与相应训练任务逐字相同。无法检查外部模型训练语料。对照开发结果与原文对比区分“文本相似度就能解决”“格式线索有预测力”和“实际模型能否仅靠格式保留高分”。

## 实验时间线

2026-12-12，新加坡时间。云端原始日志为 UTC。19:20 前后登记完成，先在本机准备并核验请求。19:22:09 重启已保留的 asia-east1-b 单台 L4，开机前把自动 STOP 缩短至 26 分钟，授权上限 30 分钟、1 美元。启动早期第一次 SCP 连接关闭，缺少包文件时解包即停止，没有推理。重试成功后约 19:23:09 启动进程，先读盘核对 4.873 GB GGUF、旧运行脚本和引擎摘要。机器使用上轮保留盘、同驱动、同引擎、相同设置，1 个槽、上下文 4096、单张卡、模型在本机回环端口可用，禁用跨请求缓存。未提供外部服务。命令如下，运行目录含已校验的上轮依赖及权重。

```bash
export LD_LIBRARY_PATH="$PWD/engine/bin:$LD_LIBRARY_PATH"
.venv/bin/python run_decision_diagnostics.py requests.json r25
```

预热首五行，不计入热调用。计时包含回环请求和输出解析，不含压缩上传、预检摘要与磁盘写出。每行保存实际顺序、耗时、token、概率及最大概率动作。每 100 ms 采样全卡显存。另设 1,150 秒进程守卫，定期检查显存和子进程。保留服务日志并以 `server.txt` 归档。按服务器每次任务释放事件交叉核验未截断、无复用、输入 token 数和 33 层卸载。运行中不按得分选取结果。

## 本机复算

在仓库根目录执行，不会开机或重新推理。对照归档评分时，程序会先核验云端输出及本地映射，新增产物均写到独立目录。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
p=.venv/bin/python
f=reports/evidence/decision-diagnostics-2026-12-12
out=$(mktemp -d)
"$p" scripts/build_decision_diagnostics.py "$out/input"
for name in requests local-map design; do cmp "$f/$name.json" "$out/input/$name.json"; done
"$p" scripts/decision_text_control.py "$out/input" --output "$out/control.json"
cmp "$f/control.json" "$out/control.json"
"$p" scripts/audit_decision_diagnostics.py "$f" --output "$out/results.json"
cmp "$f/results.json" "$out/results.json"
"$p" scripts/check_decision_transfer.py "$f" --output "$out/paired-transfer.json"
cmp "$f/paired-transfer.json" "$out/paired-transfer.json"
"$p" scripts/tabulate_decision_diagnostics.py "$f" --output "$out/tables.md"
cmp reports/decision-diagnostics-tables-2026-12-12.md "$out/tables.md"
"$p" scripts/export_decision_equations.py --output "$out/equations.tex"
cmp reports/mathematical-methods-r25.tex "$out/equations.tex"
"$p" scripts/verify_research_development.py --output "$out/checks.json"
```

## 机制证据和外部资料

- [原始 d3-flash 模型卡](https://huggingface.co/vllm-sr/d3-flash)和[决策配置](https://huggingface.co/vllm-sr/d3-flash/blob/main/decision_config.json)说明其底座为 Qwen3.5-9B。9B 是产品档位，原发布卡给出的总参数为 8.39B，包含视觉编码器。本轮只用文本，不加载多模态投影器。
- [vLLM 结构化决策说明](https://github.com/vllm-project/vllm/blob/main/docs/models/structured_decisions_models.md)说明单问前向计算在末端对候选答案编码打分。[语义路由运行时设计](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/design.md)记录了 255 路答案编码读出。本项目实际使用 [llama.cpp b11609 的决策路径](https://github.com/ggml-org/llama.cpp/blob/b11609/tools/server/server-decision.cpp)，取给定候选的归一化分数。实测 GGUF 元数据确认 qwen35、vllm-d3 和选择题温度 1。系统直接比较给出的几种动作，每个动作描述已明确写出企业知识、实时工具和缺少指代时的边界。该设计适合任务分类，但本轮没有无决策头或无说明的配对权重，无法把得分拆成底座、读出头和提示各自的贡献。
- [TurinTech 量化卡](https://huggingface.co/turintech/d3-flash-Artemis-GGUF)在其自身评测上报告 IQ4_XS 与原版动作一致率 94.5%，并披露用过评测结果筛选发布文件。这只提供量化保持大部分原有决策的外部证据，不能推断本项目 BF16 分数或声称 IQ4_XS 提升了准确率。

## 执行记录与结账核对

- 19:23:37.076 至 19:31:11.638，运行进程计时 454.56 秒，加载到就绪 5.23 秒，首次调用 156.44 ms，完整短请求热 P50/P95 为 99.00/111.76 ms。首次调用和预热不计入热分位数。4,535 个显存样本，峰值 5,374 MiB。4,499 次正式调用、5 次预热。全部 4,504 个服务端事件中缓存复用和截断均为零。逐条比对上轮完整输出，动作变化为零，归一化概率的最大绝对差为零。
- 结果压缩包 SHA-256 为 `9e820a2ec06d6f0141dfa6a3294390f6200c7a9f425d5f22b0086b2c43b72f3f`，与本地接收件一致。19:32:41.242 [确认停机](evidence/decision-diagnostics-2026-12-12/stopped.json)，实际间隔 631.916 秒。[保留磁盘](evidence/decision-diagnostics-2026-12-12/disk.json)为 READY。实例仍设 26 分钟自动 STOP。按[台湾区按需参考价](https://instances.usage.ai/gcp/compute/region/asia-east1)估算，计算费约 $0.9884\times631.916/3600=0.1735$ 美元，未计磁盘、网络、IP、税费或优惠，非账单金额。授权为本次 30 分钟和 1 美元计算费。
- 正式评分后追加 [F77](../docs/plans/2026-12-12-decision-diagnostics-followup.md) 和 [事后程序](../scripts/check_decision_transfer.py)。`paired-transfer.json` 保留固定选择的干扰、已知焦点位置的整题结果与串行耗时。使用已登记投影和旧输出，不需要新 GPU 调用。
- 初次 420 项开发测试通过。加入真实结果对齐与配对完整性检查后，[421 项通过](evidence/decision-diagnostics-2026-12-12/checks.json)，27 项会读取保留分区的测试排除。输入、映射、补充对照、主评分、事后结果、表格和公式源文件均已独立重算对比。本次复算不增加实验样本数。
