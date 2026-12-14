# 第 32 轮公开来源核查与外部对照设计

2026-12-12 · [第 32 轮方案](../docs/plans/2026-12-12-accuracy-latency.md) · [企业标注规范](../docs/real-enterprise-data-annotation-spec.md) · [第 30 轮来源表](r30-literature-2026-12-12.md)

**ShARC 开发集有 272 对同题追问与终判，涉及 465 个不同输入、24 个规则来源。** 这是打包和人工核验前的候选数。RiSAWOZ 有 2,538 个带恢复标注的用户轮，只能直接核查中文指代与省略。两者均无企业路由三分类金标。本文只核验来源和结构，不含模型结果。未做双人盲审，一致率和仲裁结果未知，人工确认分母为 0。

## 一　可复核的开发集清点

在项目虚拟环境下以 `PYTHONPATH=src .venv/bin/python` 和标准库读取。官方打包文件含多个分区，只打开下表指定的开发集成员。分区登记表只比较开发集的标识。未解压其他分区，未调用模型。本文不保存语料、回答或预测。原始包和转换文本不得放入仓库。

|发布来源与许可|取数位置|实际读取范围|
|---|---|---|
|[RiSAWOZ 作者仓库](https://github.com/terryqj0107/RiSAWOZ/tree/1e2d3be2b25a0540519db1664a172d85ddd62b29) · [MIT，Copyright (c) 2020 Jun](https://github.com/terryqj0107/RiSAWOZ/blob/1e2d3be2b25a0540519db1664a172d85ddd62b29/LICENSE) |[任务 5 包](https://raw.githubusercontent.com/terryqj0107/RiSAWOZ/1e2d3be2b25a0540519db1664a172d85ddd62b29/RiSAWOZ-data/task5-data-Unified-generative-ellipsis-and-coreference-resolution.zip)中同名目录的 `all_dev600.json`，对照[官方分区表](https://github.com/terryqj0107/RiSAWOZ/blob/1e2d3be2b25a0540519db1664a172d85ddd62b29/RiSAWOZ-data/dataset_split_ids_dict.json)|600 段完整对话，600 个不同的 `dialogue_id`、600 个不同的 `goal_id`，与登记表的开发目标集合对称差为 0。仓库根许可随包保留，未发现单列的数据许可|
|[ShARC 官方字段与 CC BY-SA 3.0](https://sharc-data.github.io/data.html) · [UCLNLP 加载器 1.0.1](https://huggingface.co/datasets/UCLNLP/sharc/blob/6f92c190f318a4f2aa4717a83746d5b1842b241f/sharc.py)|[官方包](https://sharc-data.github.io/data/sharc1-official.zip)内 `sharc1-official/json/sharc_dev.json`。加载器的 validation 指向 dev，原包按散列固定|2,270 个不同的 `utterance_id`、69 棵树、68 个不同规则片段、24 个非空来源网址。衍生材料须保留来源、改动记录和相同许可要求|
|[AmbigQA，Min 等](https://huggingface.co/datasets/sewon/ambig_qa/tree/e969d0132f4dd28c2939d55be34f1788c00ccfe7) · [BAG 所附原数据许可 CC BY-SA 3.0](https://github.com/jsbaan/belief-augmented-generation/blob/05efd2aa02903d935bfb806c7e9cce24184cd52a/data/input/ambignq_light/LICENSE)|[BAG 所附 dev_light.json](https://raw.githubusercontent.com/jsbaan/belief-augmented-generation/05efd2aa02903d935bfb806c7e9cce24184cd52a/data/input/ambignq_light/dev_light.json)，仅读开发集原问题标注，不取预测|2,002 个不同 ID。只有多解标注 1,002，只有单解标注 830，二者混杂 170。排除混杂后 1,832，与 [BAG 论文 §4.1](https://aclanthology.org/2026.inlg-long.49.pdf)一致。代码根目录的 BSD-3-Clause 不取代数据目录的 CC BY-SA|

### 开发集字节校验

SHA-256 按下载原字节或 ZIP 内指定文件解压后的原字节计算。任何不符先停用该版本并复核来源。

|对象|SHA-256|
|---|---|
|RiSAWOZ 任务 5 ZIP|`9ea1107e1503e9f6adcf62d593880b53405f269e5212a2d4585210738cd79991`|
|RiSAWOZ 开发成员|`a37ae4e1def61e9598803383c53358102569e700d2cd88df8a153631ef8601ca`|
|RiSAWOZ 分区表|`42bd584281ce71f43cc511a8fc74d886dd1dde818afcf279dd8a1021c6a14437`|
|ShARC 官方 ZIP|`72dca3f4f3ba73b1d796b40e952a80d53cd2011ef90b2168b8bcaa818f5edd1e`|
|ShARC 开发成员|`0eec74dd58bedab89d52eb1cc9eb0282196c890c49fad72fd31d7682e15b590b`|
|BAG 附带的 AmbigNQ 轻量开发文件|`6e8b69a556843bac9836444ab247adceda5168e5118aec3afefe93936533a493`|

## 二　动作映射与排除

### ShARC 英文规则追问

按字段顺序对 `snippet`、`question`、`scenario`、每轮 `follow_up_question` 和 `follow_up_answer` 各自做 NFKC、casefold、空白折叠后以元组去重。2,270 行有 2,256 种可见输入。同答重复多出 13 行，各组保留字典序最小的原始 ID。另有一组相同可见输入分别标为追问和否定，隔离两条 `70d6a5db3771a462cb10810a7da6171a2f6ceb9d`、`ec8edf4dae49f02088926ac997fe09cfce99db44`。

|原回答|原始数|去重并剔除冲突后|给定规则的封闭阅读任务|
|---|---:|---:|---|
|Yes|804|803|skip / direct|
|No|766|754|skip / direct|
|以问号结束的追问|549|547|clarify / clarify，仍需核查是否缺用户条件|
|Irrelevant|138|138|缺少适用材料与意图不明无法区分，排除|
|其余|13|13|待审，排除|

2,104 个输入可作上述初步映射。核对自然配对时，父节点无历史，子节点恰有一轮历史。要求来源网址、树、规则片段、问题和场景逐字段相等，子节点历史中的追问与父节点回答逐字相同，子节点终判为 Yes 或 No。得到 193 个不同父节点、272 个不同子节点（142 肯定、130 否定），共 272 条边，覆盖 68 棵树和 24 个网址。另有 1,639 个初映射输入不在此配对内。父节点可有多个分支，逐行统计每个输入一次，成对统计才按边计。相同网址、树或规范化规则片段连通合组，树和片段均未跨网址。至多 24 个独立来源组，低于 30 族门槛，仅描述。

只允许规则、问题、场景和已发生的问答入模。隐藏原 `answer`、`evidence`、来源和 ID。规则在两端均可见，“无历史”指缺少问答，不能同时删规则。该对照仅测缺用户条件与材料已足够时的区分，无法判定检索召回。OR-ShARC 属同源改写，不另算独立来源。

### RiSAWOZ 中文恢复

4,058 个用户轮中，省略 1,254、指代 1,050、二者兼有 234、无标记 1,520。去除分词空格后，前三类的原句与补全句均有差异，无标记轮均一致。2,538 个变化轮只说明作者作过补全。原任务可能需要查询或调用工具，不能由补全直接推出 skip，也不能由删除历史直接推出 clarify。

如构造派生任务，须固定为仅使用现有对话补全指代或省略。只显示当前原句和此前的原始问答，不显示本轮系统答复、补全句、现象、目标或状态。明确核查被补对象确实出现在可见历史且唯一，再核查删去历史时原句确实不足。仅这类配对可暂记有历史 skip / direct、无历史 clarify / clarify。以完整对话和共享目标合组。对原任务的检索、实时工具与真实恢复实体正确率不作推断。

### AmbigQA 与 BAG

原问题、全部消歧问法、派生对话和 BAG 复用项按源 ID 与规范化原问题合并。若约定必须选择一个特定意图，多解原问才可能要求澄清。明确改写仍可能需要查询。此处只复核原标注冲突，未把 1,832 个问题转换成单值路由标签，也未把 BAG 计为另一个验证来源。

## 三　仅登记的来源与后续门槛

|来源|核查结论|允许解释的范围|
|---|---|---|
|[AmazonScience/XRAG 固定版](https://huggingface.co/datasets/AmazonScience/XRAG/blob/ead86612ac265e578ffee6f838c2180fec6428d9/README.md) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)|卡片列开发集 2,985，中文问题在单语检索中 584、多语检索中 40。此前表中 300 是多语检索测试数。开发文件的[发布元数据](https://huggingface.co/api/datasets/AmazonScience/XRAG/tree/ead86612ac265e578ffee6f838c2180fec6428d9)列 LFS SHA-256 `7c7977b93ce205069b91fc701a4a5df10ec30055945869804589403bcd432a2c`。未确认用途满足非商业条款，仅核元数据，未取正文|[旧入口](../scripts/prepare_public_counterfactual_eval.py)限中文、`crossdoc_type=0` 且排除 `is_support=1`。部分支持与两篇互补分别待验证，可评分分母均为 0。若具备许可，单列仅甲、仅乙、甲乙并列、无材料、甲乙加干扰。只有两篇分别必要且联合充分时，前三种依次映射 retrieve、retrieve、skip，后两种依次映射 retrieve、skip。合并翻译、原问题和共用来源文章|
|[IBM MTRAG-UN](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a/mtragun-human) · [仓库 Apache-2.0](https://github.com/IBM/mt-rag-benchmark/blob/e0970de1b1207c2a9506adf238e6e1a22037e38a/LICENSE)|未确认上游各语料许可和独立 dev。该目录提供 reference 与四域 qrels，银行、电信待发布。666 不能作本地分母|材料不能回答时检查缺失资料，意图不足时检查缺用户条件，依赖上文时检查能否恢复，用户未理解前答时检查解释任务。四类均不自动映射动作|
|[TimelyQABench 固定版](https://github.com/kaist-dmlab/TimelyRAG/tree/5213a0c1743f23fd52a258005c3887aaf7e8cd0f)|作者表列四域，未确认单独数据许可和开发分区。未取语料|只借鉴修订链、局部覆盖和查询时点设计，整条版本链同组|

外部候选在第 35 轮前不评分，不训练、不调阈值。最终分母另需经过跨来源去重、近重复和双人语义核查，按实际 256/128 编码验证证据可见，缺关键条件时整对隔离并登记原因。无关历史、错误对象、过期版本和多候选尚缺独立自然对照，不能以这些开发集的总量补齐。即使得到自动映射的诊断结果，仍须与中文合成验证和真实企业验收分开报告。
