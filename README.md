# Laya 企业知识库路由微调

本项目在 Apple Silicon 本机训练 Laya multilingual 的决策头，输出 `retrieve`（查知识库）、`skip`（直接处理或调用实时工具）、`clarify`（先澄清）。它判断信息来源，不生成业务答案，不负责知识库权限或选择生成模型。

## 2026-12-15 证据链修复与历史表面基线

[阶段总结](reports/evidence-history-baseline-summary.md) · [history-only 实验](reports/thesis-experiments/HISTORY-SURFACE-BASELINE-V1/conclusion.md) · [证据修正](reports/thesis-experiments/EVIDENCE-CORRECTIONS-V1/conclusion.md) · [输入冻结](reports/thesis-experiments/INPUT-FREEZE-V2/conclusion.md) · [原始性能](reports/thesis-experiments/PERFORMANCE-V5/conclusion.md)

V2 平均词法余弦统一为 0.0257273，V1 为 0.0402657；原始 RAG evaluation 明确为开发选择面板，tune 包括检索方法选择。train-only 的 history-only 字符 n-gram 质心基线在 validation 上达到 87.50% 准确率和 60% 整族全对，calibration 为 82.50% 和 45%；E1/E2/解冻的整族全对均值仅为 3.33%/4.17%/9.58%。固定历史措辞可解释大部分表观表现，因此暂停同分布模型追加训练，优先独立作者和非固定动作措辞。原始性能样本已保存请求 ID、总/锁内/队列耗时、轮次、并发级别和同步边界，可独立重算 P95。最终回归执行 741 项，738 项通过、3 项跳过；110 个实验目录通过递归完整性审计。短测试继续封存。

## 2026-12-15 弱词面重合检索研究

[阶段总结](reports/weak-overlap-summary.md) · [V2 主实验](reports/thesis-experiments/WEAK-OVERLAP-V2/conclusion.md) · [设计审计](reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V2-CORRECTED/conclusion.md) · [评审修复](reports/thesis-experiments/WEAK-OVERLAP-REVIEW-FIX-V1/conclusion.md)

弱重合数据将查询与正确文档的平均词法余弦从 0.2713 降至 **0.0257273**。V1 的平均值为 0.0402657，两个版本分开报告。V2 消除英文答案词桥梁后，dense、valid_dense、lexical、hybrid 的 Recall@3 分别为 12/32、12/32、14/32、15/32。跨语言子集中 lexical 为 0/8、hybrid 为 2/8，说明词法收益存在明确边界，RRF 可利用部分互补但绝对检索质量仍不足。V1 仅保留为含英文答案词的混合语言对照。最终回归执行 731 项，728 项通过、3 项跳过；100 个实验目录通过完整性审计。短测试继续封存。

## 2026-12-15 检索机制与种子集成研究

[阶段总结](reports/thesis-next-stage-summary.md) · [回溯](reports/thesis-experiments/RESEARCH-RETROSPECTIVE-V1/conclusion.md) · [检索配对](reports/thesis-experiments/RETRIEVAL-PAIRED-V1/conclusion.md) · [压力验证](reports/thesis-experiments/RETRIEVAL-STRESS-V1/conclusion.md) · [集成](reports/thesis-experiments/ENSEMBLE-V1/conclusion.md)

在不训练新权重、不改变既有路由动作的规则下，词法检索将 oracle Recall@3 从 dense 的 2/64 提升至 64/64，RRF hybrid 为 27/64；32 个无 ID/误导 ID 压力请求上词法和 hybrid 均为 32/32。词法收益是当前合成数据的主要突破，但真实企业语义有效性仍待验证。固定三种子集成改善部分单种子均值，未稳定超过最佳单 seed，公开 AmbigQA 为 E2 0/45、解冻 3/45，不作为默认策略。新阶段回归执行 720 项，717 项通过、3 项跳过；92 个实验目录通过完整性审计。短测试继续封存。

## 2026-12-14 v4 优化阶段结果

[阶段总结](reports/thesis-optimization-summary.md) · [V3 数据](reports/thesis-experiments/V4-DATA-V3/conclusion.md) · [结构](reports/thesis-experiments/V4-STRUCTURE-V3/conclusion.md) · [解冻](reports/thesis-experiments/V4-UNFREEZE-V3/conclusion.md) · [RAG](reports/thesis-experiments/RAG-E2E-V4/conclusion.md) · [性能](reports/thesis-experiments/PERFORMANCE-V3/conclusion.md)

v4 建成 2,240 条上下文反事实请求。终审发现 V2 仍存在跨分区结构同构，因此 V1/V2 模型结果均只保留为缺陷历史。V3 解耦各分区的业务主题、历史写法、挑战组合、末轮模板和保持动作，跨分区规范结构重复为 0，数据复现逐字节一致。三种子结构比较中，E1 平均准确率 44.38%，E2 为 52.29%，配对提升 7.92 点，95% 区间为 1.98–13.54 点。三组同起点、同 900 步配对中，末层解冻将平均准确率由 47.92% 提至 56.56%，提升 8.65 点，95% 区间为 4.38–12.71 点；平均 NLL 增加 0.1211，概率质量并未同步改善。unfrozen seed17 本地 RAG 答案正确率 41.67%，E2 seed42 为 36.98%，run-3 为 14.58%，oracle 为 65.62%；Text2Vec top-3 仅命中 2/64 个正确证据。12 个模型臂的温度均降低 NLL，但均有 4–6 项开发风险门槛未通过。统一 MPS FP32 测量的最低短请求热 P95 为 53.05 ms。最终开发回归执行 695 项，692 项通过、3 项跳过；79 个实验目录通过严格完整性审计。短测试继续封存，未执行最终验收或生产晋级。

## 研究结论与复现

**已完成第 153–162 轮与第十一次十轮回顾。** [累计回顾](reports/r01-r162-review.md) · [报告](reports/r153-r162-positive.md) · [全表](reports/r162-tables.md) · [复现](reports/r153-r162-reproduction.md) · [公式 F266–275](reports/mathematical-methods-r153-r162.tex) · [设计](docs/plans/r153-r162-positive.md)

880 条新合成单句上，R152 与主候选正确率为 71.70% 与 69.77%，误查 53→30，漏检 132→166。召回至少 95% 的最低误查 337→325，差的区间触及零。热单句 p95 为 34.28 与 35.13 ms。默认 run-3 不变。暂停于第 162 轮，下次回顾 R172。

**已完成第 143–152 轮与第十次十轮回顾。** [累计回顾](reports/r01-r152-review.md) · [报告](reports/r143-r152-ranking.md) · [全表](reports/r152-tables.md) · [复现](reports/r143-r152-reproduction.md) · [公式 F254–265](reports/mathematical-methods-r143-r152.tex) · [设计](docs/plans/r143-r152-ranking.md)

138 条新合成单句上，R142 与主候选正确率为 71.74% 与 73.91%，漏检 16→14，误查均为 5。要求召回至少 95% 时最低误查 37→39，主检验未通过。交错单句热 p95 为 34.86 与 34.85 ms。默认 run-3 不变。完成第 152 轮回顾。

**已完成第 133–142 轮与第九次十轮回顾。** [累计回顾](reports/r01-r142-review.md) · [研究报告](reports/r133-r142-single.md) · [全表](reports/r142-tables.md) · [复现](reports/r133-r142-reproduction.md) · [公式 F242–253](reports/mathematical-methods-r133-r142.tex) · [设计](docs/plans/r133-r142-single.md)

预先排除 8 条多解题后，112 条新合成单句上 R132 与主候选正确率为 57.14% 与 75.89%，误检 31→3，漏检 10→13。单句热 p95 为 37.82 与 50.10 ms。旧 R132 开发集回退 24.99 点，未通过准入。默认 run-3 不变。完成第 142 轮回顾。

**已完成第 123–132 轮与第八次十轮回顾。** [累计回顾](reports/r01-r132-review.md) · [研究报告](reports/r123-r132-binding.md) · [全表](reports/r132-tables.md) · [复现](reports/r123-r132-reproduction.md) · [公式 F229–241](reports/mathematical-methods-r123-r132.tex) · [设计](docs/plans/r123-r132-binding.md)

按一次请求一个动作复算，整组排除 216 条有歧义的复合问法后，6,696 条合成开发输入上 R122 与主候选三路准确率为 66.52% 与 79.09%。主候选检索召回 84.26%，误触发 24.16%，仍未达标。无历史子集两者同为 90.51%。单题热 p95 为 23.65 与 23.95 ms。默认 run-3 不变。完成第 132 轮回顾。

**已完成第 113–122 轮与第七次十轮回顾。** [累计回顾](reports/r01-r122-review.md) · [研究报告](reports/r113-r122-events.md) · [全表](reports/r122-tables.md) · [复现](reports/r113-r122-reproduction.md) · [公式 F217–228](reports/mathematical-methods-r113-r122.tex) · [设计](docs/plans/r113-r122-events.md)

在 144 个新合成家族上，R92 与事件候选的四类准确率为 50.55% 与 66.33%，单题热中位 20.11 与 20.22 ms。只替换撤销对象名，候选双对 12/144。旧八任务整题回退，保留研究候选，默认 run-3 不变。完成第 122 轮回顾。

**已完成第 103–112 轮和第六次十轮回顾。** [第 1–112 轮回顾](reports/r01-r112-review.md) · [八版本同题比较](reports/r103-r112-unified.md) · [全表](reports/r112-tables.md) · [实验与复现](reports/r103-r112-reproduction.md) · [公式 F205–216](reports/mathematical-methods-r103-r112.tex) · [方案](docs/plans/r103-r112-unified.md)

八个合成领域共 720 项主判断。R92 三路正确 462/720，宏召回 57.95%，热单题 p95 31.35 ms。与 R82、R102 的差距在多重校正后未能分出胜负。V3 混合读出旧验证 233/240，新题 157/720。E3 为本机配方复现，权重哈希与原档不同。八臂指代四态全对均为 0/48。默认保留 run-3，完成第 112 轮回顾。

**已完成第 93–102 轮及第五次十轮回顾。** [第 1–102 轮回顾](reports/r01-r102-review.md) · [研究报告](reports/r93-r102-natural.md) · [全部结果](reports/r102-tables.md) · [复现](reports/r93-r102-reproduction.md) · [F195–204](reports/mathematical-methods-r93-r102.tex) · [方案](docs/plans/r93-r102-natural.md)

固定模型结构，制度翻转 21→6/80，动态保持 31→78/80，两项同时正确仍为 6/80。追加撤销后有 51/80 对模型输入完全相同，主判据未通过。保留 run-3。

**已完成第 83–92 轮及第四次十轮回顾。** [第 1–92 轮回顾](reports/r01-r92-review.md) · [研究报告](reports/r83-r92-role.md) · [全部结果](reports/r92-tables.md) · [过程与复现](reports/r83-r92-reproduction.md) · [F185–194](reports/mathematical-methods-r83-r92.tex) · [预登记](docs/plans/r83-r92-role.md)

静态误工具从 150 降到 30/512，动态正确从 355 降到 265/512。对象指代三态 2→16/64。会话头干扰与制度编号翻转的两项共同检验未通过，保留 run-3。

**已完成第 73–82 轮及第三次十轮回顾。** [第 1–82 轮回顾](reports/r01-r82-review.md) · [研究报告](reports/r73-r82-cross.md) · [结果全表](reports/r82-tables.md) · [过程与复现](reports/r73-r82-reproduction.md) · [F175–184](reports/mathematical-methods-r73-r82.tex) · [预登记](docs/plans/r73-r82-cross.md)

新合成场景的信息来源四问全对 0→22/48，材料四态全对 1→6/48。联合检验未通过，旧八项逐项 552→467/768。会话标记由 PXMT 换为 PX73，候选静态误调工具 58→265/384。保留 run-3。

**已完成第 63–72 轮及第二次十轮回顾。** [第 1–72 轮回顾](reports/r01-r72-review.md) · [研究报告](reports/r63-r72-assertion.md) · [全表](reports/r72-tables.md) · [过程与复现](reports/r63-r72-reproduction.md) · [F166–174](reports/mathematical-methods-r63-r72.tex) · [预登记](docs/plans/r63-r72-assertion.md)

在 96 个新合成家族上，同题四种材料全对从 1 到 2，未达到目标。拟合问题中时间提示和工具标签完全重合。事后关闭该信号，新问题错误工具判断从 76 降至 3/288，但旧工具命中也从 80 降至 25/96。保留 run-3。

**第 53–62 轮及首次十轮回顾。** [第 1–62 轮回顾](reports/r01-r62-review.md) · [实验报告](reports/r53-r62-evidence.md) · [统计表](reports/r62-tables.md) · [复现](reports/r53-r62-reproduction.md) · [F157–F165](reports/mathematical-methods-r53-r62.tex) · [预登记](docs/plans/r53-r62-evidence.md)

本轮新合成确认中，完整材料与删除有效段都判对从 7 升至 26/96，八任务逐项从 434 升至 559/768，整题仅 5/96。本机八项最坏热 P95 从 399.95 降至 67.45 ms。删去证据再加不含答案的近词索引，候选误跳检索 81/96，保留 run-3。自 R53 起每十轮回顾一次。

**第 47–52 轮。** [双版本与 Vega 研究](reports/r47-r52-laya.md) · [全量对照表](reports/r52-tables.md) · [过程与复现](reports/r47-r52-reproduction.md) · [公式 F144–F156](reports/mathematical-methods-r47-r52.tex) · [预登记](docs/plans/r47-r52-laya.md)

同一 run-3 在 Laya 0.3.21 和隔离的 0.6.0 上，240 条验证输入的动作和概率一致。新合成开发面板中，Vega 条件链相对于 mmBERT 条件链，规则双侧 51→29/128，八项逐项 297→346/512，整题均为 0/64。L4 单项最坏热 P95 为 28.08→73.74 ms。维持 0.3.21 和 run-3，未部署。

[第 41–46 轮研究记录](reports/r41-r46-rule-validity.md) · [质量与负例](reports/r46-quality-tables.md) · [本机性能](reports/r46-timing-tables.md) · [执行日志与复现](reports/r41-r46-reproduction.md)

固定训练与监督后，显式乘积将规则适用和失配双侧同时判对的家族从 243/512 提高到 250/512。增益 1.37 个百分点，95% 家族区间 −1.56 至 +4.30 点，未达到预设目标。八任务组合方案逐项 562/1,024，整题 0/128，应检索误跳 37/384。仅合成开发确认，默认仍用 run-3。

[预登记](docs/plans/r41-r46-rule-validity.md) · [执行约定](docs/plans/r41-execution.md) · [推导 F128–F138](reports/mathematical-methods-r41-r46-plan.tex) · [实现 F139–F143](reports/mathematical-methods-r41-r46-observed.tex) · [检出概率](docs/plans/r41-r46-power.json)

[前 40 轮总体回顾](reports/r01-r40-retrospective.md) · [第 38–40 轮证据筛选、性能和复现](reports/r38-r40-evidence.md) · [预登记](docs/plans/r38-r40-evidence.md) · [公式 F123–F127](reports/mathematical-methods-r38-r40.tex)

第 40 轮八任务中，按子任务筛选材料后，三种子逐项正确率从 46.22% 到 51.17%，整题从 0 到 1.04%。本机三遍最坏热 P95 从 306.36 到 121.41 ms，检索误跳仍达 62.50%。合成开发结果不足以支持上线，保留 run-3，自动跳过关闭，长请求仅显式启用。

[第 37 轮配对训练](reports/r37-paired-training.md) · [预登记](docs/plans/r37-paired-training.md) · [公式 F116–F122](reports/mathematical-methods-r37.tex)

固定第 36 轮 B 的数据和推理结构，新验证 80 族。联合训练的长题切换双侧正确率提高 0.74 个百分点，保持下降 1.56 点，整题下降 0.23 点，区间均包含零。普通重复训练的切换和整题均值更高，但误跳更多。两组实测路径均在本轮时延预算内，质量未通过，保留 run-3。

[第 36 轮同题换历史](reports/r36-history-transfer.md) · [预登记](docs/plans/r36-history-transfer.md) · [公式 F110–F115](reports/mathematical-methods-r36.tex)

固定训练预算，原位替换 324 个请求。在 66 个新合成验证家族中，长题应该改动作的任务双侧正确率从 12.79% 提高到 23.90%，应保持的任务从 73.04% 降到 68.89%。三个种子方向一致。多处变化时无关任务更容易被改错，公开中文指代双侧退化，保留 run-3 默认配置。

[第 31–35 轮研究结论](reports/r35-confirmation.md) · [扩量及消融](reports/r32-data.md) · [性能记录](reports/r34-latency.md) · [复现与公式](reports/r31-r35-procedure.md)

新增 1,980 条合成训练请求与 810 条不同作者的合成验证请求。按训练内四折选择的 M0 在新短题命中 442/540，长题全部动作命中 139/270，旧独立长集由 W 的 46/72 降到 29/72。新集计时达到预算，旧短集尾延迟仍有超限。未达质量要求，保留 run-3 默认策略，不作为上线结论。

[2026-12-12 研究总报告](reports/research-report-2026-12-12.md) · [实验日志](reports/experiment-log.md) · [训练数据诊断](reports/dialogue-shortcuts-2026-12-12.md) · [材料充分性](reports/evidence-sufficiency-2026-12-12.md)

v3 在合成开发集上完成训练与对照。冻结编码器的混合读出在旧短验证正确 233/240，在保留相同末轮、改变历史的自由对话上只正确 15/64。仅凭末轮标点就能在短训练的家族四折中猜对 1,200/1,200。长请求也未达到开发目标。默认保留 run-3，关闭自动 skip，长路径仅显式启用。没有通过独立盲测或企业验收。训练前可用项目虚拟环境运行只读审计，输出需为新路径。

```bash
out=$(mktemp -d)
PYTHONPATH=src .venv/bin/python scripts/audit_train_signals.py --output "$out/train-signals.json"
```

## 默认模型的 v2 数据与标注

run-3 的第二阶段数据在 `data-v2/*.jsonl`：**516 条独立编写的合成场景**，覆盖技术、运维、运营、常规/行政。训练300、验证72、校准72、新测试72；每个领域的retrieve/skip/clarify均衡，所有类别含单轮与多轮。场景及标签由AI协助编写、规则映射及代理审核，没有真实客户记录或实际企业事实答案，尚未经企业领域专家验收。

每条记录包含领域、标签、标注理由、完整对话、场景组、来源和分区。例子：企业 SDK 兼容范围 → retrieve；读取当前 Pod 状态 → skip；读日志并结合内部事故复盘 → retrieve；仅翻译给定内部文档 → skip；无历史的“它能用吗” → clarify。

标签指完成请求是否需要额外企业资料，不表示对应知识库已有答案。实时查询本身不算 RAG。已有对话能恢复对象时应继续任务；仅缺少答案时不能标成 clarify。

少量客户指代场景仍需补足客户/session语境，已标记在 `data-v2/annotation-review.json`。本轮训练及测试数据保持不可变；这些标注歧义不能作为确定业务验收。

第一阶段的数据保留在 `data/`：1,344条模板记录、80个家族，另有52条边界诊断。模板测试75%而边界诊断38.46%，因此补充自然场景并在新的固定测试集上验证；旧测试不会转入训练。最终指标仍只是小型中文合成实验，不能作为企业生产准确率，也未验证英文等其他语言。详见 `reports/results.md` 和 `reports/dataset-v2-audit.md`。

## 本机安装与使用

Python 3.13，依赖版本见 `requirements.lock.txt`。需要支持 PyTorch MPS 的 Apple Silicon；CPU 可运行但未承诺速度。

```bash
cd /Users/wangtao/claude_project/laya-enterprise-router
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
export PYTHONPATH="$PWD/src"
./run.sh infer --model checkpoints/final --text '公司 SDK 支持哪些 Python 版本？'
./run.sh evaluate --help
```

当前本地开发入口是 `checkpoints/final`，指向 `checkpoints/run-3`。权重不纳入 Git，历史候选在磁盘清理后可能只保留哈希、训练记录和归档证据。CLI 支持 `--state-json` 传入完整对话。调用时保持 schema、选项顺序、长度和 FP32 配置一致。E3 归档核验、离线复现及固定 `run-3` 启动方式见 [研究模型卡](reports/model-card-v3.md)。

## 训练与复现

基础权重存放于 `checkpoints/base`，来源 `convaiinnovations/laya` multilingual，固定快照 `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`。编码器和 act_head 冻结，只训练 type_emb/head/scorer 共 14,770,945 个参数，监督交叉熵；本实现没有运行官方 RLCD 或全量微调。

```bash
./run.sh dataset --output data
./run.sh challenge
./run.sh dataset_v2 --output data-v2
./run.sh train \
  --base-model checkpoints/base --data-dir data --output checkpoints/replay-v1 \
  --device mps --epochs 12 --patience 3 --batch-size 4 --accumulation 4 \
  --max-len 256 --head-max-len 128 --lr 0.0003 --seed 42
./run.sh train \
  --base-model checkpoints/replay-v1 --data-dir data-v2 --output checkpoints/replay-v2 \
  --device mps --epochs 12 --patience 3 --batch-size 4 --accumulation 4 \
  --max-len 256 --head-max-len 128 --lr 0.0001 --seed 42 --balanced-loss
./run.sh evaluate --base-model checkpoints/base --trained-model checkpoints/final \
  --data-dir data-v2 --device mps --output reports/evaluation-replay.json
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

合成开发阶段可用隔离回归入口。它排除直接读取封存分区的测试，并在 Python 进程内拦截对这些数据文件的意外打开。

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/verify_research_development.py --output /tmp/laya-development-regression.json
```

输出目录必须为空。验证集 NLL 选择最佳轮次；独立校准集拟合温度，并选择保守 skip 阈值（经验精度≥99%，至少覆盖20条）。测试集和挑战集仅用于最终评估。低置信度 skip 回退到 retrieve；校准集达到 99% 经验精度不等于生产保证，实际 skip 覆盖率及误跳过必须另行验证。本轮最终模型的自动 skip 默认关闭，`model_choice` 保留原始分类，`action` 是策略后的结果。

## 常驻开发 API

```bash
./run.sh serve --model checkpoints/final --device mps
curl http://127.0.0.1:18082/health
curl http://127.0.0.1:18082/route -H 'Content-Type: application/json' \
  -d '{"state":[{"role":"user","content":"按公司运维手册说明生产回滚步骤"}]}'
```

模型只在服务启动时加载一次，推理串行执行，默认仅绑定本机。请求不支持覆盖 schema；多轮请提交按时间排序的完整 state。命令行 `infer` 每次启动会重新加载权重，其总耗时不能当常驻决策延迟。`--long-task` 为显式启用的实验路径。恢复默认路径时停止实验进程，使用 `./run.sh serve --model checkpoints/run-3 --device mps` 启动并重新查询 `/health`。研究结论及正式校准和盲测状态见 [研究总结](reports/thesis-research-summary.md)。

## 成本与后续数据

本轮不调用收费 API，模型加载与训练均本地。费用不包含设备折旧和电力，不能据此宣称零总成本。冻结编码器降低训练内存；推理仍运行整个编码器，微调不会自动缩小模型或明显加速。

接入企业前，建议收集去标识的真实问题，覆盖各业务线、隐含企业语境、多轮省略、实时工具与知识库混合请求。按用户会话及时间隔离，人工复核标注，用独立测试集检查企业知识问题的漏检率，再决定是否启用自动 skip。合成数据不能替代这一轮验收。

基础模型来源：[Laya 源仓库](https://github.com/NandhaKishorM/laya)、[模型卡](https://huggingface.co/convaiinnovations/laya)。基础权重及上游代码的使用和分发需遵循各自许可。
