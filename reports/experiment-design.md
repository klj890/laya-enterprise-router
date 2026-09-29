# 实验设计与边界

日期：2026-09-28。硬件：MacBook Pro M3 Pro（11 CPU、14 GPU、18GB 统一内存）。实际设备 MPS，FP32，无收费 API、无云端训练、无实际企业资料。

固定任务：一个 choice 问题，按顺序 retrieve / skip / clarify；完整对话作为 state。训练前冻结 schema、场景级分区和数据生成种子 42。encoder 和 act_head 冻结；head/type_emb/scorer 训练。此为监督 CE 微调，不是 RLCD、LoRA 或全量编码器训练。

## 模型选择

run-1：学习率 5e-5、3 轮、微批次 4、累积 4。验证准确率首两轮约 38.46%，第三轮 42.31%，验证 NLL 仍约 1.08；训练损失接近三分类随机水平，表现为欠拟合。

在读取测试集/挑战集预测前，规定 run-2：从原始 base 起训练，学习率 3e-4、最多 12 轮、patience 3，其他条件相同。以验证 NLL 最低的轮次保存。最终在两次 run 的验证 NLL 中选较低者；不根据测试预测再次修改模型。

## 校准与策略

独立 calibration 数据拟合温度（[0.5, 5] 内 451 点 NLL 搜索），去掉上游按选项数量覆写的温度，保持导出模型与 Laya Agent 的概率一致。策略阈值使用 Agent 同样的四位小数概率，以校准集 skip 经验精度≥99%、至少覆盖20条选择最高覆盖阈值。未达标则禁用自动 skip；低置信度 skip 回退 retrieve。

训练完成后、读取测试/挑战预测之前，发现最初阈值仅覆盖1条正确校准样本。加入最小覆盖要求20，先以确定性失败检查复现，再修正并仅重跑校准；权重不变。这仍不是统计保证，模板相关性没有被20条最低要求消除。

该策略只覆盖 skip；模型将 retrieve 错判为 clarify 时仍会漏检，报告会单列全部漏检与过度澄清。99% 是小型合成校准集上的经验精度，没有置信区间或生产保证。

## 最终验证

训练程序从不打开 test/challenge。最终报告比较同一 schema、同一测试集、同一最大长度、同一 FP32 和 MPS 条件下的 base 与选定模型。分别记录原始 Agent 分类和保守部署策略，不能用策略改善掩盖模型原始分类。

速度：warmup 后单请求 Agent 分词、前向、解码、策略的 P50/P95；不包含模型加载、HTTP 网络、检索或生成答案。批次 forward 计时另列，不能当单请求延迟。仅短合成输入、串行请求；未验证长会话与并发。

80 个家族由模板扩成 1,344 条，同家族变体不是独立样本；held-out 各分区仅 12 个家族。52 条独立手写 challenge 也是合成数据。准确率无论多高，都只能称本地合成实验结果。

官方微调参考：[Laya notebook](https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb)。本实现为单机 MPS 适配，没有沿用 CUDA/NCCL 多卡方式。
