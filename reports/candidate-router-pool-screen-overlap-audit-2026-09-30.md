# 候选路由请求池与旧公开筛选题的重叠审计

日期：2026-09-30。仅做离线精确 `state` 比对；不运行候选模型、不读取新候选 outcome、不修改既有数据集或分区。

现有 `candidate-router-v1` 请求池共 3,234 条，来源为旧 `data-v3` 合成场景 1,800、FollowBench 中文 893、IFEval 541；分区 train 2,046、validation 539、calibration-fit 329、calibration-cert 320。旧 `public-screen-v1` 开发筛选共 120 条，IFEval/GSM8K/BBH 各 40。

通过逐条比较完整 `state`，发现 **40 条精确重叠**，均为 IFEval 且均落在当前池的 train 分区；其余 80 条旧筛选题未在当前池中找到精确 `state`。其中一个重叠例子是旧 `public-screen-v1:ifeval:1f854431879106d26b66f1537dfea8a3cf639b2f0232b92ade331ab872d8be60` 对应池内 `ifeval:2416`。旧筛选使用哈希 request_id，池使用 IFEval 原 key，因此只比较 ID 会漏掉这 40 条。

**处置：当前池不得直接宣称“与旧开发筛选隔离的新训练集”。** 至少要把这 40 条及其 connected group 从未来新矩阵中隔离，并重新审计分区、来源/派生关系、近重复和语义重叠；不能就地改写既有冻结 manifest，也不能把旧 120 题重分为独立 validation/test。即使精确排除后还有 3,194 条请求，也只是未获完整答题 fixture、answerability、verifier、PII/许可及候选结果审计的请求池，不是 3,194 条可训练样本。旧 `data-v3` 是 RAG 三路由标签场景，尤其不能直接当作模型答案质量标签。

可重放输入：`data/candidate-router-v1/public-screen-v1/requests.jsonl`、`data/candidate-router-v1/requests/{train,validation,calibration-fit,calibration-cert}.jsonl`。精确匹配定义为 JSON 解析后的整段 `state` 等值；本审计不证明非匹配题没有模板、翻译、文档或语义派生关系。此发现不改变已冻结的 4B/9B 120 题评分或正式训练门禁。

后续使用独立的 `candidate-pool-isolation-v1` 清单，把公开筛选题及 pilot/hard/medium/bridge 四套旧开发 seed 合计 360 条作为已知排除源，按完整对话精确/规范化匹配，并把命中扩展到当前池的已声明连通分量。结果仍为 train 中 40 条排除、其余 3,194 条 `no_known_overlap`；清单 `training_ready=false`、`semantic_independence=unverified`。输入逐文件哈希、逐请求决定及分区计数见 `reports/evidence/candidate-pool-isolation-v1/`。此版本尚无跨 schema 原始记录与显式派生关系 sidecar，不能据此宣布剩余请求独立。
