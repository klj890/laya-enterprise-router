# 实验日志原始记录索引　第四至第七轮

2026-12-12，新加坡时间 UTC+8。研究问题是企业知识路由器能否判断当前材料是否足以作答，并在不相关材料发生变化时保持决策。全部为既有 AI 合成场景。没有生成新问题，没有回填测试答案，也没有调整原验收门槛。结论只适用于这里列出的开发材料。

[原研究目标和门槛](../docs/plans/2026-09-28-rag-routing-precision.md) · [第三轮的训练数据诊断](dialogue-shortcuts-2026-12-12.md) · [第四至六轮分析](context-transfer-2026-12-12.md) · [第七轮详细报告](note-control-2026-12-12.md) · [逐条复跑核对](evidence/context-replay-2026-12-12/summary.json) · [全部矩阵及案例](evidence/context-ledger-2026-12-12.json)

## 一、每次决策所依据的证据

| 轮次 | 预先要回答的问题 | 实际控制和改变 | 观察结果 | 后续决定 |
|---|---|---|---|---|
| 四 | 现有训练材料增加对照后能否处理真实措辞变化的合成对话 | 固定 run-3 及原训练，比较不加、单消息、两条消息、两条消息加差分 | 家族折外正确 34、36、36、49，分母 108。自由对话 15、16、18、18，分母 64。应切换双对均为 2/24 | 暂不能认定会利用历史。分开输入问题和背景，检查仅凭背景猜标签的程度 |
| 五 | 隐藏问题后，是否还能靠背景给出高分 | 同一中文编码器，分别只看问题、只看背景、看双段，再加入原混合及绑定训练 | 前三组家族折外正确 41、91、80，分母 108。仅背景组绑定三问 0/128，双段 2/128 | 检查训练集中是否同时要求看问题和看背景 |
| 五后审计 | 哪些家族同时具备两个方向的约束 | 只统计已有单元，不补缺口，不拟合 | 原短 0/400、原长 0/200、成对和三元 0/42、绑定 32/32 家族有完整交叉，覆盖 256 条 | 利用已有完整组合测试交叉监督，不调用验证标签 |
| 六 | 抵消问题或背景各自的加性信号能否改善对象判断 | 保持第五轮最后一组全量输入，仅加四项差分损失 | 折外三问全对 10→17，验证 2→1，均为 128 组。自由对话 31→30，原长整题 11→8 | 复核发现备注和归属可能同时变化，分开比较 |
| 七 | 消除备注变化或直接要求备注不影响预测，能否改善归属切换 | 两个复现组、三种备注条件、一个备注不变组 | 验证每组四次全对均为 0/64。即使只用无备注组合监督，加入备注后归属双对仍为 0/64 | 停止本类损失变体搜索，下一阶段检查原长请求为什么大量错判为 skip |

各轮“基线”含义不同。第四轮是冻结 run-3 混合读出。第五轮的配对差值参照仅背景。第六、七轮基线为第五轮的双段编码加原混合训练、108 条历史材料及 384 条绑定训练。以上均为内存读出，没有修改模型参数、默认路由策略或线上服务。

## 二、首次执行的证据链

以下是本机文件系统记录的方案文件和结果文件创建时间，便于还原先后顺序。首次运行没有统一的进程起止日志，不能将这两列相减当作耗时，也不能用复跑时间冒充首次执行时间。各结果文件记录代码和方案哈希，保留首轮输出原件。覆盖审计是在第五轮结果之后提出的追加检查。

| 实验 | 方案文件创建 | 结果文件创建 | 执行代码 | 首次输出 |
|---|---|---|---|---|
| 四 | [14:36:42](../docs/plans/2026-12-12-context-transfer.md) | 14:39:07 | [迁移](../scripts/validate_context_transfer.py) | [四组](evidence/context-transfer-2026-12-12.json) |
| 五 | [14:40:56](../docs/plans/2026-12-12-context-controls.md) | 14:42:26 | [输入消融](../scripts/validate_context_controls.py) | [五组](evidence/context-controls-2026-12-12.json) |
| 追加审计 | [14:43:55](../docs/plans/2026-12-12-context-coverage.md) | 14:43:58 | [覆盖审计](../scripts/audit_context_coverage.py) | [四批材料](evidence/context-coverage-2026-12-12.json) |
| 六 | [14:46:18](../docs/plans/2026-12-12-joint-supervision.md) | 14:48:06 | [交叉监督](../scripts/validate_joint_supervision.py) | [两组](evidence/joint-supervision-2026-12-12.json) |
| 七 | [14:51:38](../docs/plans/2026-12-12-note-control.md) | 14:53:24 | [备注对照](../scripts/validate_note_control.py) | [六组](evidence/note-control-2026-12-12.json) |

### 输入和实现约束

- 第四轮来自原短训练 1,200 条、原长训练 200 请求的 930 个子项，以及[18 对](../scripts/context_pair_training.py)和[24 组三元](../scripts/context_relation_training.py)中的 108 条原背景和问题。去掉训练辅助提示和无关锚题。每个来源按原顺序对家族编号模 4 留出，分折不依赖预测。分组统计以家族为单位。
- 第五轮新增[绑定材料](../scripts/short_evidence_panel.py)和[独立构造的长开发面板](../scripts/independent_long_development.py)。读取同一对话的角色与可见文本，长任务经原结构拆分器取得当前任务和共享背景。仅问题组不输入历史，仅背景组不输入当前任务。无背景统一为空。训练与验证面板各有 32 个绑定家族，每族 12 行。第六、七轮沿用相同输入，以绑定家族原出现顺序模 4 分折。
- [64 条自由对话](../scripts/free_dialogue_cases.py)只用于诊断。原短验证 240 条、原长验证 80 个请求、绑定验证 384 条、自由对话 64 条、独立长开发 72 个请求均为已知面板。新增训练、验证、评估生成器都在代码快照及原始输出中保留身份信息。多次读取已知开发结果会引入研究选择偏差。
- 三类动作按 retrieve、skip、clarify 固定顺序直接取最大分。错过检索、错误检索、错误澄清分别统计。直接处理和实时工具都属于 skip，按 expected_execution 另列结果。计算按参考动作匹配的正确率，未实际执行后端。完整请求只有全部子项均正确才计为正确。重复条件的多次预测不能当作独立样本。
- 冻结读出采用请求等权岭回归，惩罚 0.001。差分损失权重 0.05，无模型初始化或梯度更新。家族重采样使用项目协议种子 20260928 和 10,000 次重采样。固定家族划分不能说明更换划分后的稳定性。

### 首次运行命令

在项目根目录执行，保留原参数和首次路径用于追溯。已有输出的命令会拒绝覆盖。复跑应使用下节的新目录命令。

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src
.venv/bin/python scripts/validate_context_transfer.py --device mps --output reports/evidence/context-transfer-2026-12-12.json
.venv/bin/python scripts/validate_context_controls.py --device mps --output reports/evidence/context-controls-2026-12-12.json
.venv/bin/python scripts/audit_context_coverage.py --output reports/evidence/context-coverage-2026-12-12.json
.venv/bin/python scripts/validate_joint_supervision.py --device mps --output reports/evidence/joint-supervision-2026-12-12.json
.venv/bin/python scripts/validate_note_control.py --device mps --output reports/evidence/note-control-2026-12-12.json
```

## 三、同机独立进程复跑

为补全首次运行缺少的进程记录，在保留首次证据的条件下重新运行五个脚本。每次启用新进程，使用同一主机、输入、代码和模型。后续实验仍按照各自脚本引用原始前序证据。不同轮次的首次结果和复跑结果通过 SHA-256 分开标识。这项工作验证同机复现，不提供跨硬件、跨数据或独立第三方复现证据。

[环境清单](evidence/context-replay-2026-12-12/environment.json)记录 macOS 27.2.1、arm64、Python 3.13.2、PyTorch 2.11.0、Transformers 5.17.0、NumPy 2.5.3、Laya 0.3.21、Tokenizers 0.23.2，宿主机 MPS 可用。项目工作区存在未提交内容，不能仅凭 Git HEAD 重建。环境清单逐文件记录当时项目脚本、运行时代码和开发输入的哈希。首轮权重身份由每轮输出记录。复跑使用相同权重。

- run-3 权重 SHA-256 为 `bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9`。第四轮同时核对模型配置、分词器和 schema。
- 本地中文 Text2Vec 权重 SHA-256 为 `0c855515479137398ce4ea985628548d4e8ed8c5764656dac966d6a24f39e721`。使用本地固定快照，禁止静默联网下载或回落到 CPU。复现包不含模型和虚拟环境。

| 实验 | 复跑开始 | 复跑结束 | 进程秒数 | 逐条比对数 | 命令、退出码、日志及哈希 |
|---|---|---|---:|---:|---|
| 四 | 14:55:18.942 | 14:55:58.588 | 39.641 | 3,128 | [记录](evidence/context-replay-2026-12-12/context-transfer-run.json) |
| 五 | 14:55:58.589 | 14:56:39.455 | 40.853 | 7,510 | [记录](evidence/context-replay-2026-12-12/context-controls-run.json) |
| 追加审计 | 14:56:39.456 | 14:56:43.101 | 3.644 | 无预测，核对全部计数 | [记录](evidence/context-replay-2026-12-12/context-coverage-run.json) |
| 六 | 14:56:43.101 | 14:57:14.814 | 31.706 | 3,556 | [记录](evidence/context-replay-2026-12-12/joint-supervision-run.json) |
| 七 | 14:57:14.816 | 14:57:55.693 | 40.857 | 10,668 | [记录](evidence/context-replay-2026-12-12/note-control-run.json) |

五个进程均退出 0。复跑器仅排除顶层 timing_seconds，其他 JSON 字段全等。共核对 24,862 条预测记录，包含不同组重复使用同一输入的结果。按各轮分母复算为 4×782 + 5×1,502 + 2×1,778 + 6×1,778。独立核数脚本另从逐条预测重建混淆矩阵、执行类别和长请求分桶，按原编号重新配对 192 组训练折外与 192 组绑定验证，不依赖原实验的文本配对函数。

### 分阶段耗时

单位为秒，每格顺序为首次运行 / 同机复跑。冷加载包括本进程的模型初始化，中文模型还包括权重摘要。首次编码是第一批。后续编码为各面板实际累计时间，包含缓存命中，不能直接换算成线上 P95。第四轮最后一列只含拟合和折外预测，其他轮还包含全量预测。首次总进程耗时未留存。

| 轮次 | 批量 | 冷加载 | 首次编码 | 后续编码合计 | 拟合及预测 |
|---|---:|---:|---:|---:|---:|
| 四 | 16 | 1.835 / 1.799 | 0.404 / 0.270 | 29.608 / 30.375 | 0.229 / 0.235 |
| 五 | 32 | 0.645 / 0.466 | 0.390 / 0.248 | 29.316 / 29.715 | 0.235 / 0.254 |
| 六 | 32 | 0.668 / 0.459 | 0.409 / 0.245 | 24.060 / 24.596 | 0.180 / 0.199 |
| 七 | 32 | 0.649 / 0.490 | 0.417 / 0.252 | 24.524 / 24.831 | 0.488 / 0.735 |

四轮均在 MPS 使用 FP32 编码，岭回归在 CPU 使用 FP64。未测量峰值显存、进程峰值内存或实际服务并发吞吐。只读审计没有模型推理阶段。

### 可重复执行的操作

使用[复跑器](../scripts/replay_context_studies.py)和[独立核数脚本](../scripts/audit_context_record.py)。以下第一条 Python 命令需要本地权重与宿主机 MPS。只复核既有结果时可跳过该命令，将下一条的 --replay 参数改为 reports/evidence/context-replay-2026-12-12。输出目录和文件均需为新路径。

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src
out=$(mktemp -d)
.venv/bin/python scripts/replay_context_studies.py --output-dir "$out/replay"
.venv/bin/python scripts/audit_context_record.py --replay "$out/replay" --output "$out/ledger.json"
.venv/bin/python scripts/verify_research_development.py --output "$out/tests.json"
```

查看案例时，在台账 cases.binding 或 cases.binding_oof 中通过 ids 定位。original 为无备注时的完整对话，with_note 为替换后的第一条消息。每组 predictions 第一项为无备注动作，第二项为有备注动作。tables 的行列均按参考动作在前、预测动作在后。逐项原始 ID、每个面板的门槛计算和差异区间保存在各轮首次输出。

## 四、异常、修正与剩余限制

- 开发检查先后记录为 [320 项](evidence/context-development-checks-2026-12-12.json)、[323 项](evidence/context-coverage-checks-2026-12-12.json)。第六轮[首次运行](evidence/joint-development-checks-2026-12-12.json)有一个测试错误地把 128 个交叉组合预期成 64 个。核查后确认每个对象都可搭配带备注或不带备注的版本，每个已覆盖样本恰好参与两次。只更正了测试并增加计数约束。[复查](evidence/joint-development-recheck-2026-12-12.json)通过 326 项。该异常没有触发重训或改写原预测。
- [第七轮开发检查](evidence/note-control-checks-2026-12-12.json)共发现 359 项，执行 332 项并全部通过。另 27 项会打开封存分区，按开发协议排除。进程内文件访问保护未记录被拦截的读取。测试通过只说明所列开发检查通过。
- 模型在原长验证上仍未达到总体及 2、4、8 项各桶 80% 的要求。继续关闭正式校准与独立验收，保持默认模型。没有为此申请云端资源。原始数据来自合成编写，尚缺合格的外部样本和独立人工复核。

## 五、后续每轮记录要求

运行前写明研究问题、预期可证伪现象、固定输入及其来源、分区与泄漏检查、唯一改变的因素、主指标和停止条件。运行时保存实际命令、时间戳及时区、环境与权重版本、数据哈希、输出和退出码。运行后保留每组预测、正确与失败样例、分母、基线逐条得失、冷启动与后续批量耗时，并记录偏离方案之处和原因。即使结果为负或进程失败，也新建记录保留原件。仅在证据支持时改变下一步，不得通过修改评估样本提高通过率。
