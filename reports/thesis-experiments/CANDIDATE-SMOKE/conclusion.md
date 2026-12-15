# CANDIDATE-SMOKE 研究结论

## 观察结果

unfrozen17 通过真实 E3 重载验证：320 条 validation、NLL 0.036981、6 个目标 tensor 全变、132 个其余冻结 tensor 不变、logits 有限。

## 证据范围

MPS FP32、data-v4 validation，部署策略按预期阻断 deployment_ready=false。

## 研究决定

保留研究候选的独立评估路径，不通过标准部署 infer 绕过未校准策略。

## 限制

重载与预测一致不替代独立盲测、真实 RAG 答案质量或生产准入。
