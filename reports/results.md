# 最终本机微调结果

2026-09-28，MacBook Pro M3 Pro、18GB，PyTorch MPS，FP32。独立项目路径：`/Users/wangtao/claude_project/laya-enterprise-router`。

**已完成实际训练、导出、重新加载和测试。可用于本机开发验证；数据是AI合成场景，尚未通过真实企业样本或领域专家验收。**

## 数据与训练

最终数据位于 `data-v2/`：516条独立编写场景，train300 / validation72 / calibration72 / newtest72。技术、运维、运营、常规/行政四领域，每域每类均衡。包含企业专有知识、公开知识、实时工具、足够提供的文本、混合请求和多轮指代。每条有label、label_reason、reason_type、state、group_id、source及split。

这些是对真实业务问题类型的模拟，未提供或伪造真实公司制度答案，也不是实际客户对话；相似任务类别仍有相关性。测试72题仅为小型合成验证，各领域18题。中文训练与评测，不承诺英文等语言效果。

初始基于 `convaiinnovations/laya` multilingual（固定快照55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851）。第一阶段模板测试75%，自然边界38.46%，暴露泛化不足；保留在results-v1.md。本阶段从run-2最佳权重继续，在另建自然数据上训练；旧test/challenge均未加入训练，不能把旧结果与新72题直接计算提升量。

冻结encoder/act_head，仅训练type_emb/head/scorer，共14,770,945参数（全模型321,908,998参数）。监督CE，不是RLCD、LoRA或全量编码器微调。lr1e-4、batch4×accum4、最多12轮、patience3、seed42。验证NLL选择epoch 12，实际运行12轮、228优化步。温度2.53由独立calibration选择；没有用newtest调参。

新测试SHA256：`d76652992b9170a2c271382399b41c8c0d4271e968dd5caec4d2024dabfd2191`。训练前固定，数据审核检查全部分区与v1无完整/规范化精确重复。实际权重审计冻结138个tensor无变化；31/32决策层tensor发生变化。

## 同一新测试集的原始分类

| 模型 | 准确率 | Macro F1 | retrieve召回 | skip精度 | clarify召回 |
|---|---:|---:|---:|---:|---:|
| 原始基础权重 | 29.17% | 0.2442 | 4.17% | 26.09% | 58.33% |
| 最终微调权重 | 63.89% | 0.6206 | 95.83% | 60.00% | 45.83% |

| 领域 | 原始分类准确率 |
|---|---:|
| 技术 | 66.67% |
| 运维 | 61.11% |
| 运营 | 66.67% |
| 常规/行政 | 61.11% |

补充视图：将skip和clarify都视为‘当前不检索’，只判断是否需要RAG：
- 基础：63.89%。
- 微调：81.94%。

二分类折叠不能说明澄清与直接处理区分正确；实际三类指标仍以表格为准。11条对象指代场景存在标签语境歧义，独立复核记录在data-v2/annotation-review.json；固定数据与标签未按预测结果改动，这也是本轮指标的限制。

## 默认开发路由策略

自动skip 关闭；校准阈值None，最低经验精度99%、最低覆盖20条。校准合成样本并不提供生产精度保证。低置信度skip回退retrieve，clarify保留。API的model_choice是原始分类，action是策略后结果。

新测试策略准确率48.61%；自动skip 0/72（覆盖0.00%），skip精度未启用；企业知识需求漏检0/24，其中误跳过0；过度澄清6条。关闭skip也不能消除错误clarify造成的漏检。

## 延迟与成本

常驻Agent、warmup后72条短输入串行测量，包含分词/前向/解码/策略，不含模型加载、HTTP、知识库和生成答案。未验证长会话和并发。

| 模型 | P50 | P95 |
|---|---:|---:|
| 基础 | 35.23 ms | 50.56 ms |
| 微调 | 32.79 ms | 38.69 ms |

模型结构没有变小；单轮计时可能受热缓存和系统状态影响，不能把延迟差异当作微调加速的因果证据。

最后一轮训练实测总耗时139.4秒（含初始化、验证、校准、导出）；MPS allocated峰值1.41GiB、driver峰值1.84GiB。不是整机/进程RSS峰值。完整FP32最终权重约1.29GB。前两轮训练耗时另见training-cost.json。

没有外部收费模型API调用；电力、设备折旧、Codex会话额度未计入。RAG覆盖减少只是在此合成集上的策略行为，不代表实际业务费用节省；检索单价、生成token费用与业务流量没有测量。

## 2026-09-29 本地候选模型 smoke

为“请求 + 候选模型信息 -> 自动选择模型”的新方向，已在单张 A100 40GB 上实际运行 `Qwen/Qwen3.5-4B` BF16 非 thinking 配置。5 条 train-only 运行 smoke 全部完成；模型加载 3.715 秒，5 条平均生成 3.045 秒，后 4 条 warm-resident 平均 2.899 秒 / 21.643 token/s，峰值 reserved 7.94 GiB。没有付费 LLM API 调用。

这不是正式候选 outcome 或质量验证：样本仅用于链路检查，3/5 输出触及 64-token 上限，TTFT 未测，且优化 kernel 尚未安装。原始证据和完整边界见 `reports/local-candidate-smoke-2026-09-29.md`。

随后完成 `pilot-seed-v1` 离线数据门禁：60 条 AI 合成确定性任务，train48 / validation12，15 个完整 family；自包含、fixture 支撑和预期澄清各 20 条。严格 verifier、专用 schema 和冻结 hash 审计已通过，完整仓库 110 项 unittest 全部通过。当前仅 `data_ready=true`；正式候选 outcome 仍为 0，执行与训练门禁保持关闭。详见 `reports/pilot-seed-v1-preparation-2026-09-29.md`。

L0 随后完成 60/60 条真实本地推理，严格通过 57 条（95%），validation 12/12；无 OOM、timeout、截断、重试或付费 API 调用。平均完成时延 568.29ms，P95 922.66ms，峰值 reserved 约 7.94GiB。三条失败分别为一次 fixture 数值错误和两次过度澄清字段。该 seed 对 4B 已接近天花板，不据此继续付费运行更大候选；详见 `reports/pilot-seed-v1-l0-results-2026-09-29.md`。

为避免简单 seed 的天花板效应，下一轮已离线冻结 `hard-seed-v1`：60 条 AI 合成确定性任务，train40 / validation20，覆盖 5 个领域、15 个完整 family。独立算法重算 60/60 标准答案一致，完整仓库 unittest 119/119；使用此前缓存的固定 Qwen3.5-4B tokenizer 离线预检为 124–1,802 token，均低于 4,096，无截断。本轮未使用 GPU 或付费 API，真实 hard-seed outcome 仍为 0；只有 4B 出现至少 6 个语义失败且横跨至少 2 个领域才扩展到 9B。详见 `reports/hard-seed-v1-preparation-2026-09-29.md`。

随后在新 A100 40GB 实例完成 hard seed 真实推理：4B 通过 11/60，9B non-thinking 通过 16/60，两次均 60/60 执行成功且无基础设施异常。两候选在 15 条上有通过/失败分歧，但逐请求 oracle 合并也只有 21/60（35%），绝对质量不足，暂不训练路由器或继续扩大模型。4B/9B run wall 分别为 33.89秒/46.19秒，P95 为 701.41ms/970.86ms，峰值 reserved 为 8.47/17.40GiB；不含在线网络和排队。完整结果和门禁修复见 `reports/hard-seed-v1-results-2026-09-29.md`。

复用同一实例和已下载 4B 权重执行 10 条 train-only thinking 可行性探针。首条在 60 秒单请求上限触发 timeout，总 wall 64.43秒，运行立即停止且未重试；其余9条未执行，不计作质量失败。当前 reference kernel 配置下不扩大 thinking 预算、不运行 9B thinking，详见 `reports/hard-seed-v1-thinking-probe-2026-09-29.md`。

为寻找可训练的候选互补区间，构建并执行了 `medium-seed-v1`：60 条新合成确定性任务、15 family×4、train40 / validation20。Qwen3.5-4B BF16 non-thinking 60/60 执行成功，但严格通过仅 11/60；41 条语义错误、4 条 schema 错误、4 条无效 JSON。整轮 wall 29.32秒，模型加载3.26秒，热请求平均417.13ms、P95 481.31ms，峰值 reserved约8.60GB。结果命中预冻结的 `pass<=24` 难度审计门禁，因此未运行9B，也未进入路由训练。详见 `reports/medium-seed-v1-preparation-2026-09-29.md` 和 `reports/medium-seed-v1-l0-results-2026-09-29.md`。

为在简单seed的57/60与medium/hard的11/60之间寻找桥接区间，构建并执行了`bridge-seed-v1`。4B为49/60，命中预冻结扩模门禁后执行9B，得到55/60；两者均60/60执行成功，无OOM、timeout、截断、重试或付费API调用。4B/9B热请求平均429.47/463.13ms，P95为471.28/668.49ms，峰值reserved约8.57/18.05GB。两者共同通过47条、4B独有2条、9B独有8条、共同失败3条，oracle为57/60，但只比最佳单候选增加2条且4B独有成功不足3条，因此未达到路由训练门槛。详见`reports/bridge-seed-v1-preparation-2026-09-29.md`和`reports/bridge-seed-v1-results-2026-09-29.md`。

随后冻结 `public-screen-v1` 公开开发筛选集：IFEval、GSM8K、BBH 各40条，共120条唯一 family，全部为 `screening_dev`。只使用 IFEval 既有 train 请求与匹配 provenance、GSM8K train 和 BBH 六个固定任务文件；官方 IFEval strict checker、上游 LICENSE、commit、输入及生成物 hash 均随 manifest 锁定。独立验证发现的三类 manifest 重哈希绕过已修复，focused unittest 6/6、全量 164/164、compileall 和 diff check 通过，当前无未解决 P1/P2。尚未运行候选模型，`outcome_count=0`、`execution_ready=false`、`training_ready=false`。该数据可能存在公开训练污染且仅覆盖英语公开任务，不是独立测试或企业验收。下一阶段把“质量互补”与“保持9B质量的经济降级”作为两条不同门槛，详见 `reports/public-screen-v1-preparation-2026-09-29.md`。

公开筛选 GPU 执行器随后在本地冻结，固定 Qwen3.5-4B/9B revision 与模型身份、BF16 greedy non-thinking、按来源输出预算、4096输入、30/900/1800秒硬 deadline 和零重试。4B runner/plan hash 分别为 `59aa8e49e5f73c786e4eaec2941ffad681905c97760200236284a4226338e9ee` / `8cf26502ea463226245d2f1fe3d8acdf968befbfea6456ff6b07b4d9e4a05b5d`。9B plan 只有在完整4B证据通过扩模门槛后才生成并锁定。独立验证完成 CPU 模拟120条、证据重放与攻击复验；runner focused unittest 16/16、全量180/180、compileall和diff check通过，当前无未解决P1/P2。本轮仍未连接GPU或运行模型，不能报告公开筛选质量或成本结果；warm经济计时也不含分词、H2D、评分、加载、切换、排队和网络。

随后在复用的A100服务器启动冻结4B执行。首条IFEval输入52 token，在30秒硬上限前未完成，父进程记录timeout并按零重试停止；attempted 1、completed 0、未执行119、整轮wall 39.50秒，9B不获授权。Transformers报告缺少`causal_conv1d`和`flash-linear-attention`优化kernel并回退reference实现；这与超时相符但不能据单例认定唯一根因。该结果是执行协议失败，不是0%质量结果。GPU随后释放为0 MiB占用，证据已持久化并下载，详见`reports/public-screen-v1-4b-results-2026-09-29.md`。

离线冻结`public-screen-v2-feasibility`性能门禁，保持v1的120条数据与checker不变，不读取outcome或评分。40条IFEval按明确word下界采用1024/1536/3072 token上限，GSM8K/BBH为256，总最大容量65,024 token；40个机械witness的79项官方checker通过，但Qwen tokenizer容量仍pending。新探针只做5次合成固定长度生成、180秒封顶，使用修正后分离的总耗时预测与单请求watchdog公式决定900秒预算是否可行。独立验证focused 11/11、全量191/191、CPU stub和攻击检查通过，无GPU调用；详见`reports/public-screen-v2-feasibility-preparation-2026-09-29.md`。

`public-screen-v2-feasibility`随后在A100 40GB完成5/5合成容量探针。实际环境为Python 3.12.4、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 5.17.0、BF16；模型总加载4.43秒，64/64热生成2.85秒，4096/256生成11.87秒，峰值reserved约9.73GB，保守吞吐18.99 tokens/s。按冻结公式预测120条需5327.24秒，未通过900秒门禁，因此未运行正式筛选、未生成质量outcome，也未授权9B。执行前修复了`TorchVersion`字符串子类被严格类型检查误拒的运行时兼容问题，数据与门禁不变；详见`reports/public-screen-v2-feasibility-4b-results-2026-09-30.md`。

随后改用vLLM 0.30.0/A100/BF16做版本化容量探索。串行v3b五个有效合成探针约26–28 token/s，按65,024输出上限的冻结预算公式预测约4020秒，仍不适合900秒筛选；第六个长探针人工止损，不能称完整门禁结果。固定batch-8的v4合成探针3/3完成，15组上限共9728步，实测保守每序列速率23.061 token/s、预算预测792.561秒，放行受限正式筛选。旧输入长度预检误把Transformers返回的BatchEncoding字段数当token数，容量生成测速不受影响；后来独立核验120题真实输入34–246 token。详见`reports/public-screen-v3-vllm-4b-feasibility-2026-09-30.md`及`reports/public-screen-v4-batch8-feasibility-4b-results-2026-09-30.md`。

v4正式启动先因该BatchEncoding类型错误在首批生成前停止，completed 0；修正并重新冻结的v4b保留全部120题、cap与checker，实际120/120执行成功，wall259.407秒。严格通过67，规则不匹配31，截断22（GSM8K占18）；官方/冻结评分重放通过。原`expansion_gate=false`且`semantic_evaluable=false`，因此9B与路由训练未获该协议授权。此为公开`screening_dev`上固定预算的4B配置结果，不是未截断模型能力、独立测试或企业验收；批处理wall不能推断在线单请求经济收益。详见`reports/public-screen-v4b-batch8-4b-quality-results-2026-09-30.md`。

另行版本化为“固定token预算下的模型配置筛选”后，用4B的31条真正严格不匹配（跨3来源）触发仅9B容量探针，不改写原v4b扩模失败结论。v5探针因额外预留90秒导致临界情况下过早拒绝；修正后v5b在9B/A100/vLLM0.30/BF16完成3/3合成探针，wall137.741秒，预算预测896.231秒（≤900），但最长批次外推watchdog306秒（>300），故`execution_ready=false`。按冻结止损规则没有运行9B公开题质量推理，也没有生成配对路由训练数据；详见`reports/public-screen-v5-9b-budget-feasibility-results-2026-09-30.md`。

随后显式新建`paired-screen-next-v1`开发协议，保持旧v5b门禁失败结论不变，只放行一次实际硬截止内的9B质量尝试。复用同120题、cap、15组、checker、4B原始证据，9B/A100/BF16/vLLM0.30完成120/120，wall277.377秒，严格通过68、规则不匹配29、固定预算截断23。本地与远端评分重放一致；4B/9B共同通过54、4B独有13、9B独有14、共同未通过39，双模型oracle81/120，低于预设96/120开发筛选门槛。无正式路由训练、独立测试或在线经济效果结论；详见`reports/paired-screen-next-v1-9b-quality-results-2026-09-30.md`。

其后以不读outcome的固定哈希分层抽取每来源4题做`paired-serial-latency-v1`，两模型各12条驻留C=1/batch1新生成并重评分，24/24完成，阶段wall330.083秒。4B/9B TTFT中位数91.523/93.188毫秒，总时延中位数4.847/6.384秒；逐题9B/4B总时延比中位数1.146。该12题小面板不支持生产P95/P99或经济收益结论，价格仍为null。TTFT实现经独立审查修复vLLM离线默认关闭stats问题，本地全仓231/231测试通过；详见`reports/paired-serial-latency-v1-results-2026-09-30.md`。

本轮停止新增GPU和正式训练；下一阶段先离线审计39条共同失败、重新冻结与旧开发题隔离的新数据分区及基线接口，再决定是否需要另行预算的cap诊断或候选扩充。当前冻结停止/准入清单见`docs/plans/2026-09-30-post-screen-next-gates.md`。

已把39条共同失败逐条整理为可重放的人工复核包，绑定原请求、verifier、cap、两模型完整响应、原outcome及哈希；18条双方截断、20条双方完整严格不匹配、1条混合，全部`pending_human`，没有改动原评分或生成训练标签。详见`reports/paired-failure-audit-v1-2026-09-30.md`。

对12题×2模型的串行/批处理原始响应做离线逐项配对：24/24请求与输入token数一致，但只有13/24响应逐字相同，1/24严格通过状态翻转（4B IFEval由批处理失败到串行通过），截断状态无翻转。两种执行模式的outcome不得混为同一训练标签；详见`reports/paired-serial-batch-response-drift-v1-2026-09-30.md`。

现有3,234条候选路由请求池与旧120题开发筛选做精确state比对，发现40条IFEval完全重叠，全部落在当前train分区；现有池不能直接称为“与旧筛选隔离的新训练集”。移除精确重叠后的3,194条也尚无完整fixture/verifier、候选outcome或语义派生排重证明。详见`reports/candidate-router-pool-screen-overlap-audit-2026-09-30.md`。

独立生成`candidate-pool-isolation-v1`逐请求清单，绑定冻结请求池及360条旧开发请求的文件哈希；已知连通分量闭包排除40条，3,194条仅标记`no_known_overlap`，`training_ready=false`且语义独立性未验证。清单和分区计数位于`reports/evidence/candidate-pool-isolation-v1/`，生成器为`src/enterprise_router/candidate_pool_isolation.py`。本地全仓243项unittest通过；本清单不生成训练标签。

## 使用

`./run.sh infer --model checkpoints/final --text '按本公司发布规范说明生产回滚审批'`

`./run.sh serve --model checkpoints/final --device mps`，默认 `http://127.0.0.1:18082`。服务只加载一次模型，串行推理。请求格式见README。

交付目录真实MPS HTTP联调通过，44项unit/数据检查通过。联调是接口契约验证，不是语义全绿：最终模型对‘按公司运维手册说明生产回滚步骤’原始误判skip，由策略回退retrieve；对无历史的‘那个方案能用吗’误判retrieve。详见api-smoke-final.json。测试服务已停止，按上面命令启动开发服务。

训练及数据生成可复现，固定依赖requirements.lock.txt。完整预测/混淆矩阵/概率一致性/计时见evaluation-v2.json；标注审核见dataset-v2-audit.md；原始误分类例子见failures-v2.jsonl。当前权重不足以直接承担生产自动路由；接入企业前需收集去标识真实问题，由领域专家复核，按会话和时间独立验证，特别考察漏检、skip精度与覆盖率。
