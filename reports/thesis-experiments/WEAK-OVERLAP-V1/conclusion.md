# WEAK-OVERLAP-V1 研究结论

## 观察结果

四种检索策略已在冻结的 cross_lingual/misleading_surface/paraphrase_zh 场景上完成全量评分，分层结果均已保存。

## 证据范围

32 个独立合成 retrieve 请求、96 篇近重复文档；评分前哈希校验通过。

## 研究决定

按分层 Recall、答案正确率和失效证据结果判断条件性收益，不用含 ID 子集结果替代一般能力。

## 限制

样本量较小且均为合成 pending_human；没有真实企业文本、开放式生成或最终独立测试证据。
