# 从 30 轮失败案例到可检验的研究方向

2026-12-12 · [内部复算与 A1–A4](r30-retrospective-2026-12-12.md) · [26 篇论文的 BibTeX](r30-literature-2026-12-12.bib) · [已有综述](../docs/decision-model-literature-and-models.md) · [历史数据标注规范](../docs/real-enterprise-data-annotation-spec.md)

**优先研究信息缺口由谁补、已有证据属于哪个任务。** 第 29 轮 W 在独立长 72 题中对 46 题。若只允许补漏问，完美判断也仅到 48 题。若只纠正多问并知道正确后续动作，理论上可到 61 题。但原长方向相反，补漏问可从 13 增到 44/80。一个全局阈值很难同时解决这两个目标。项目要先诊断每类错误，再决定是否值得拟合新读出。

## 检索与证据边界

按对象指代、材料充分、规则有效、背景干扰、语言恢复、训练数据偏差、低成本交互七个方向定向检索。先完成项目回放记录，再查文献。Google 学术[实际查询](https://scholar.google.com/scholar?hl=en&q=question+answering+context+sufficiency+irrelevant+context+clarification)返回 HTTP 403，提示自动查询受限，浏览器连接不可用。站内限定搜索也未得到可用论文结果。本次未获得 Google 学术结果列表、引文数或排序。

实际纳入 24 篇 ACL Anthology 会议及 Findings 论文、2 篇 ICLR 会议论文。另交叉查阅 arXiv、作者页面、GitHub 和 Hugging Face 数据卡。检索式包括 `open retrieval conversational machine reading ShARC`、`sufficient context retrieval augmented generation`、`counterfactually augmented data spurious correlations`、`Chinese dialogue ellipsis coreference`、`temporal overlapping evolving documents`、`irrelevant context retrieval robustness`。筛选以是否能直接解释一种既有错误、提供能分开控制的变量或可核对的标注为准。按题名与正式页面去重。查阅题录、摘要、相关方法与数据章节，未逐篇复现实验。这是定向综述，没有系统综述的全量覆盖保证。文中数字来自论文或仓库，未下载整套语料，未测本项目模型在这些数据上的分数。

## 一　能直接影响研究选择的证据

### 1. 测量“应改变”和“应保持”，同时防止人为对照引入捷径

- [Ribeiro 等，CheckList，ACL 2020](https://aclanthology.org/2020.acl-main.442/)区分最小功能、不变性和方向性测试。[Gardner 等，Contrast Sets，Findings 2020](https://aclanthology.org/2020.findings-emnlp.117/)通过局部改动检验决策边界。项目已有末句相同的成对样本，可先用 A1 统计双侧都正确，补充“应切换却没切换”和“切换了但方向错”。
- [Joshi 与 He，ACL 2022](https://aclanthology.org/2022.acl-long.256/)说明只改变少数特征，可能让模型忽略其他有用特征并放大伪相关。[Verma 等，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.589/)在 ShARC 中发现四类可利用模式，包括最后一轮回答和对话长度。第 3、8、30 轮已经有类似警讯。先建立只看长度、末轮标点、轮数、对象位置和历史有无的简单基线。消除某个标记后重新评估，区分“标记能预测”和“模型依赖该标记”。
- [Hagström 等，CUB，ACL 2026](https://aclanthology.org/2026.acl-long.1151/)比较七种上下文利用方法和 11 个模型，简单合成条件与自然样本的表现存在落差。当前项目全部企业开发事实为合成场景。应将旧合成、外部原生、人工审核企业样本分表，不能用翻译后的同一来源充当独立迁移验证。

### 2. 判断信息缺口的来源，避免一律要求用户补充

|缺口|本项目应考虑的动作|最相关的外部依据|
|---|---|---|
|用户没有指定唯一目标、必填参数或待处理原文，且历史无法恢复|clarify|[ShARC，EMNLP 2018](https://aclanthology.org/D18-1233/)将规则、已知场景和追问分开。[CLAMBER，ACL 2024](https://aclanthology.org/2024.acl-long.578/)用约 12K 样本区分歧义识别与追问质量|
|仅末句依赖历史，历史足以确定目标|恢复目标，再判断是否需要查资料|[RiSAWOZ，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.67/)含中文省略和指代标注。[Su 等，ACL 2019](https://aclanthology.org/P19-1003/)的人标改写可用于核对补回哪些成分|
|目标明确，已有材料缺本企业规则、缺有效版本或缺关键值|retrieve。缺企业资料不等于缺用户意图|[Joren 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html)将上下文本身是否足够和模型能否使用材料分开。[S2G-RAG，ACL 2026](https://aclanthology.org/2026.acl-long.1185/)显式给出仍缺的证据项|
|目标明确，已有材料足够，或只需实时工具、直接处理|skip，同时分别记录 direct 与 live_tool|[MTRAG-UN，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.503/)把检索材料无法回答、问题含糊、依赖上文和用户没理解前答分开。四类没有直接对应本项目三个动作|

[AmbigQA，EMNLP 2020](https://aclanthology.org/2020.emnlp-main.466/)将同一问题的多个合理解读拆为明确问法。只有业务要求选定一个解读、现有上下文又不足时，多解才支持询问。[Lauriola 等，LREC 2022](https://aclanthology.org/2022.lrec-1.502/)提出先判断能否读懂，再判断可理解问题是否需要澄清。[AskBench，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.845/)还区分缺意图和错误前提。建议单独标记前提错误，避免把它们硬塞进缺参类；对于约定外情形保留待审状态。

### 3. 对象、条件与时间必须落在同一条有效证据上

[EMT，ACL 2020](https://aclanthology.org/2020.acl-main.88/)按规则条件跟踪是否已满足。[ConditionalQA，ACL 2022](https://aclanthology.org/2022.acl-long.253/)把答案和对应适用条件一起评价。两者都适合检查第 19–20 轮的“命中了对象却没有值”。[TimelyRAG，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.398/)专门处理新修订覆盖部分旧条款的情况。[TEMPO，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.291/)覆盖 13 个领域、1,730 个问题和 3,976 个分解步骤，适合借鉴按步骤标明证据，而非只给整题总分。

**建议的最小对照**　保持用户选 A 不变，独立改变 A 与 B 的资料是否有效。再保持文档不变，只改变用户选择。另保留两者都有值、都缺值、没有明确选择、旧版本仍适用于用户所问历史时点等情况。分别评估选对象、条件是否满足、材料够不够、最终动作。若 B 的有效规则使模型把用户目标从 A 改成 B，即使两者最终动作碰巧相同，也要登记对象错配。对象真值只给评分器。

### 4. 背景相关不代表必须改判，部分支持不代表可以停止检索

[Yoran 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8011b23e1dc3f57e1b6211ccad498919-Abstract-Conference.html)发现直接过滤也会丢掉有用材料，并研究相关与无关上下文混合训练。[Amiraz 等，ACL 2025](https://aclanthology.org/2025.acl-long.892/)将无关段落造成的干扰程度作为可测量量。第 30 轮的 102 个新增错误中有 96 个来自固定项，应保留“同主题但错对象”“同对象但错属性”“同条款但时期不对”和普通无关背景四个分组。干扰强度如依赖模型预测，只能在训练分区内用折外结果计算，报告全量及各层分母。

[XRAG，Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.849/)的部分支持和跨文档互补可直接启发一项压力测试。对一个需要两份材料的任务分别提供无材料、仅甲、仅乙、两份齐备、两份加干扰。只有在每份都必要且联合充分的人工核验成立时，才期望前面三种继续查、后面两种跳过。中文问题不意味着所有证据都是中文。

### 5. 消费级硬件下先测试联合读出，控制额外编码

[开放式会话阅读研究，Findings EACL 2023](https://aclanthology.org/2023.findings-eacl.154/)讨论硬标签串联的误差传播。[SELF-multi-RAG，Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.622/)将是否检索、改写与段落判断分开。[ColBERTv2，NAACL 2022](https://aclanthology.org/2022.naacl-main.272/)保留词级交互并处理多向量存储成本。三者提供结构启发，均未证明我们的 3 亿级模型需要生成式多轮推理。

先保持 run-3、输入长度、两视图和批次固定，比较联合三分类、辅助条件监督加三分类、硬覆盖三种输出。交互候选先用任务和证据向量逐维乘积、绝对差，与线性相加对照。若仍不能处理对象和属性交叉，再测受限词级交互。必须包含两条证据都需要或都无需的样本。不能用只选最高分的结构排除多条证据。报告加载、首次、单项与整题热 P50/P95、吞吐、峰值内存或显存；达不到原 60 ms 时保留失败。不得将文献的生成准确率、召回率或排序指标直接换算为路由准确率。

[ASCEND，LREC 2022](https://aclanthology.org/2022.lrec-1.788/)含 23 名双语说话人、10.62 小时自然中英混说。可以用转写分析切换发生在动作、实体还是修饰语，独立于语音识别错误。它没有企业路由标签，不能把混说本身当作澄清理由。

## 二　外部数据怎样借用

下列规模均为原论文或发布页口径。没有一套可不经复核直接充当企业三分类金标。仓库许可证标识与上游内容授权分别记录，未核准的数据只作方法参考。外部评测分区不回填训练。

|优先级与数据|可借鉴的观测量或原字段|分区、可用性与限制|
|---|---|---|
|P0 [RiSAWOZ 作者仓库](https://github.com/terryqj0107/RiSAWOZ)|[论文](https://aclanthology.org/2020.emnlp-main.67/)约 11,200 段中文人际任务对话，12 领域、逾 15 万话语。用省略、指代、对话状态核对恢复对象及所在轮|按完整对话分组。原始状态只做监督或评分，不能泄漏给模型。仓库显示 MIT，需核对具体数据文件来源。可恢复正例不能自动给出不可恢复反例|
|P0 [ShARC 数据与字段](https://sharc-data.github.io/data.html)及 [OR-ShARC](https://github.com/Yifan-Gao/open_retrieval_conversational_machine_reading)|ShARC 的 question、scenario、history、snippet 可输入；evidence、answer 仅评分。OR-ShARC 把初始问题改得更明确并独立放置规则库，可对比是否已有材料|按 tree_id 并联同规则来源分组。两者同源，禁止跨训练和评估复用。发布页列 CC BY-SA 3.0。原论文摘要约 37K，[官网概述](https://sharc-data.github.io/)约 32K，须以固定发布版实数为准。Yes/No 均可能表示已有答案，Irrelevant 需复核|
|P0 [XRAG 数据卡](https://huggingface.co/datasets/AmazonScience/XRAG/blob/main/README.md)|[论文表 2](https://aclanthology.org/2025.findings-emnlp.849.pdf)多语检索设置中中文列 300 例。is_support 0/1/2 表示无、部分、充分。crossdoc_type=2 允许两篇互补|按同一问题、翻译版本及来源文章关联分组。标注 CC BY-NC 4.0，含非商业限制。当前只建议在许可允许的研究范围作外部诊断，不直接进入商用训练。300 是论文表格分母，未经本地筛选|
|P0 [IBM MTRAG-UN 数据说明](https://github.com/IBM/mt-rag-benchmark/tree/main/mtragun-human)|[论文](https://aclanthology.org/2026.findings-acl.503/)666 个会话各取一个任务、超过 2,800 轮、6 个领域。适合区分意图不足、依赖上文与材料不能回答|作者 README 标明银行和电信材料及相应任务待发布。不能以 666 作为本地可用数。优先核对 Govt、Cloud 等已列来源和各自条款。作为外部评测保留。部分任务经拼接或模型辅助后人工核验，非原始企业日志|
|P1 [AmbigQA / AmbigNQ](https://aclanthology.org/2020.emnlp-main.466/)|14,042 个原始问题，多解与消歧改写成对，适合测错误追问和漏问|按原始问题分组。适用于单意图约定，明确后允许 retrieve 或 skip。英文开放域，须核对具体版本与上游条款|
|P1 [ConditionalQA](https://aclanthology.org/2022.acl-long.253.pdf)|论文报告训练侧 436 份文档、2,338 个问题。用答案条件和多答案结构核查材料是否够用|按文档分组。能给多个条件答案时未必需要追问。长度和语言迁移单列，许可未核准|
|P1 [TimelyQABench](https://github.com/kaist-dmlab/TimelyRAG)|作者表列法规、高校政策、企业政策和服务条款四域，各 3 万文档、3 千查询。借鉴相近修订与目标时点|[论文第 5 页](https://aclanthology.org/2026.findings-emnlp.398.pdf)注明韩文合成数据。按条款版本链分组。只借鉴结构，不能当作真实中文企业制度，不假设已获数据使用许可|
|P2 [中文改写](https://aclanthology.org/P19-1003.pdf)、[CLAMBER](https://aclanthology.org/2024.acl-long.578/)、[ASCEND](https://aclanthology.org/2022.lrec-1.788/)|分别覆盖省略恢复、歧义类别、中英口语切换。Su 等论文的数据表为 4 万例，20 万是候选规模|只借鉴现象分层。改写模型擅长补词不代表能判断何时不应补词，缺少证据时保留未知。原始语料许可、隐私和来源需另核|

### 现有项目能直接复用的部分

[公开反事实脚本](../scripts/prepare_public_counterfactual_eval.py)已有 XRAG 和 AmbigQA 两个适配入口。[既有说明](../docs/public-counterfactual-eval-script-design.md)及[11 月 29 日记录](validation-implementation-2026-11-29.md)支持的是合成夹具和打包冒烟。核对本地 run-3 的 `max_len=256`、`head_max_len=128`。脚本目前只选 XRAG 中文且 `crossdoc_type=0`，并跳过 `is_support=1`。**最需要验证的“部分支持”和“两文互补”正好不在现有入口内。** 保持原协议不动，新条件另列。对每一类报告原始数、许可与字段筛选、重复组、打包截断、整组保留和最终可判断数。不得只保留模型能答对的样本，不能静默裁掉决定性条件。

## 三　下一轮的最小研究方案（建议，尚未执行）

1. **先用本地数据验证覆盖。** 在已有训练分区按完整家族统计两种关系。固定任务变背景看正确动作是否应变，固定背景换对象看证据归属是否应变。列出三类动作间六个有向切换、三种保持，以及 direct 与 live_tool 的分层。按独立家族、规范化输入和原始行分别计数。没有相应标签的格子记“未知”，不能当作零例或自动补出标签。
2. **明确标注责任。** 沿用[项目标注规范](../docs/real-enterprise-data-annotation-spec.md)的任务明确性和企业资料需求。补充目标对象、缺失条件、谁能补充、支持片段位置、材料覆盖程度、适用时点及是否改变动作。先由两名独立标注者在看不到模型预测的条件下核对样本，分别记录一致率、分歧原因与未决数。保留“缺用户条件且同时缺规则”的组合，先问必要条件，补回后再重新判断检索。
3. **先做行为诊断。** 基线固定 run-3、R29 W 和 R30 DL，另列 R11 双重判断作历史参考。公开数据优先选一个中文恢复来源和一个含规则与追问的来源，分别报告，不同语言与不同能力不能直接比较。原 12 个语言家族及其改写不得训练。多轮、同文档、同版本链、同源翻译按连通组隔离。如外部数据不支持三路动作，只评相应能力或允许动作集合。
4. **先估计可修复空间再训练。** 用 A3 排除在目标面板没有足够改进空间的单向覆盖器。仅在本地训练折内调参，预先固定候选、同设备、同输入、同样本预算和主指标。原开发面板做回归检查，不选阈值。保留自由对话、规则冲突、漏检和错误跳过记录。若只能通过多问提高召回，或固定项大幅退化，记录失败。
5. **输出证据。** 同时报 A1 的双侧正确、A2 的整题正确、分方向混淆、每种干扰下原对变错和原错变对、冷加载与热时延。少于 30 家族不报项目正式区间。分流判断不得读取评测用的焦点标注。若可信训练家族不足，先完善数据采集和复核，再决定是否需要新模型或 GPU。

## 四　可写进论文的研究假设

**H1**　在训练行数、领域和动作配比相同时，跨家族切换与保持覆盖更充分的训练子集，能否提高未见来源的双侧正确率。若只提高同模板得分，证据不支持迁移。

**H2**　相同编码预算下，区分“用户能补充的缺口”和“知识库能补充的缺口”，能否同时减少错误追问和错误跳过。若只改变澄清频率，双侧与整题无改善，不能宣称恢复能力提高。

**H3**　将对象、属性值和有效期绑定到同一证据片段，能否比语义最高分或硬串联更好地抵抗错对象、错版本干扰。若需要真实目标标签指明相关段才能获益，应报告为先知诊断。

以上假设和方法迁移均为本项目建议。外部论文的问答、检索、改写或语音识别成绩不构成本项目准确率或性能证据。
