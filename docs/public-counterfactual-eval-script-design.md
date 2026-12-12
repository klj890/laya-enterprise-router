# 公开反事实路由诊断

转换和评分入口为 [prepare_public_counterfactual_eval.py](../scripts/prepare_public_counterfactual_eval.py)。当前已用合成夹具验证输入协议、分组、打包和评分。实际运行公开诊断需要本地持有固定版本的源文件。

## 诊断口径

| 来源与问题语言 | 同家族变体 | 原始动作的诊断映射 |
| --- | --- | --- |
| XRAG 中文 | 无文档、单篇充分支持、长度匹配的干扰文档 | 在「只用指定公开资料」的任务约定下，充分支持对应 `skip`，其余对应 `retrieve` |
| AmbigQA 英文 | 原问法、上游标出的明确问法 | 在「只回答提问者意图中的一个解读」的任务约定下，原问法对应 `clarify`，消歧后接受 `retrieve` 或 `skip` |

XRAG 在 `language=zh`、`crossdoc_type=0` 的题中选择 `is_support=2` 和 `is_support=0` 的文档。重复问法优先保留可纳入的 `a_type=corrected` 记录。中文指问题语言，引用文档可为其他语言。正负文档使用相同模板，按完整序列中的 state token 数选择最接近的一对，默认每对差距最多 15 token。

AmbigQA 接受原始注释列表及 Hub 的列式 JSON。入选的 `multipleQAs` 注释需要至少两个不同问法及互不重叠的答案集合。脚本按注释原顺序选第一条能完整打包的消歧问法。上游答案只用于筛选，在模型输入中仅保留问法和任务约定。词形不同的同义答案和语义上不足以区分的问法仍需要人工复核。

两个诊断轴都由上游注释和上述任务约定派生。固定企业 schema 将公开知识列入 `skip`，XRAG 的 `retrieve` 对应补查**指定公开资料**，因此结果只能衡量该诊断映射下的行为。AmbigQA 也只衡量单一解读约定下的澄清行为。两项诊断的来源、语言和任务同时变化，结果不能用于估计跨语言差异或企业知识库漏检率。论文应同时披露输入来源、转换淘汰和筛选偏差。[XRAG 数据卡](https://huggingface.co/datasets/AmazonScience/XRAG) · [AmbigQA 数据卡](https://huggingface.co/datasets/sewon/ambig_qa)

## 离线转换

分别提供单个来源配置与分区导出的 UTF-8 JSONL，保留上游 `id` 和原始字段。按需要选择一个或两个来源。每个来源的 40 位 commit SHA 由操作者提供，工具同时记录本地文件 SHA-256。源文件获取、版本归属和使用许可由输入准备阶段核验。

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/prepare_public_counterfactual_eval.py prepare \
  --checkpoint checkpoints/run-3 \
  --xrag-jsonl "$XRAG_JSONL" --xrag-revision "$XRAG_REVISION" \
  --ambigqa-jsonl "$AMBIGQA_JSONL" --ambigqa-revision "$AMBIGQA_REVISION" \
  --output /tmp/laya-public-counterfactual
```

转换时只加载目标 checkpoint 的本地 tokenizer、schema 和配置，复用推理路径的 Laya 选择题头、会话序列化、词元和分隔符打包。配置、schema、tokenizer 文件均记录 SHA-256。当前 `run-3` 与重建 E3 的已记录长度配置为 `max_len=256`、`head_max_len=128`，state 的可用容量按各自实际打包结果计算。任何保留变体都必须完整进入序列。无可打包组合时淘汰整组，并记录 `layout_truncation`。长文档原样输入，因而短布局可能淘汰大部分或全部 XRAG 家族。此时应报告覆盖不足。使用另一个 checkpoint 时重新转换和披露样本构成。[研究模型卡](../reports/model-card-v3.md)

输出目录包含 `diagnostic.jsonl` 和 `manifest.json`。每行有 `id`、`group_id`、`state`、兼容运行时加载器的 `label`、`accepted_raw_actions`、来源、语言、变体角色和逐条打包计数。`label` 是兼容编码的代表值，评分以 `accepted_raw_actions` 为准。清单按来源和语言记录输入数、有效家族数、输出数和淘汰原因。同一来源内会剔除重复输入，转换过程没有读取企业数据的任何分区。输出分区为 `diagnostic`，可用 `read_rows(path, "diagnostic")` 读入非空结果。诊断文件属于独立评测制品。

## 评分与论文记录

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/prepare_public_counterfactual_eval.py score \
  --data-dir /tmp/laya-public-counterfactual --model checkpoints/run-3 --device cpu \
  --output /tmp/laya-public-counterfactual-score.json
```

也可提供 `--predictions` JSONL，字段为 `id`、`model_choice`，必须覆盖全部输出 ID。模型模式校验打包制品，记录权重指纹，采用本机 FP32 的原始分类。输出按来源、语言和诊断轴记录各变体命中数，以及**整组全对数、家族分母和整组全对率**。空来源的率是 `null`，并保留转换淘汰原因。报告只包含分组指标，且明确标记 `enterprise_acceptance=false`。模型模式分别记录加载用时和前向批次用时。前向计时从批次准备完毕开始，网络和业务端到端时延需另测。
