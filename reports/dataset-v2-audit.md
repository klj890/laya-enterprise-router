# v2 自然中文场景数据审核

日期：2026-09-28。本次新增 `dataset_v2.py`、`data-v2/` 与专属测试，保留 v1 不变。训练与新测试表由本代理分别设计；验证、校准表由另一代理在读取已固定表后独立设计，存于 `dataset_v2_calibration.py`。所有记录均为 **AI 设计的虚构企业场景与合成标签**，不是客户原话、人工专家标注或领域专家验收。

没有调用外部 API、运行训练或根据模型结果修改新 test。新 test 在主流程开始 v2 训练之前完整落盘，SHA-256 被测试固定为 `d76652992b9170a2c271382399b41c8c0d4271e968dd5caec4d2024dabfd2191`。

## 数量与形状

| Split | 行 / 场景组 | 每领域 × 标签 | 每标签总数 | 多轮行 | 多轮比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 300 | 25 | 100 | 84 | 28.0% |
| validation | 72 | 6 | 24 | 24 | 33.3% |
| calibration | 72 | 6 | 24 | 24 | 33.3% |
| 新 test | 72 | 6 | 24 | 24 | 33.3% |
| 合计 | 516 | 43 | 172 | 156 | 30.2% |

technical / operations / business / general 的 retrieve / skip / clarify 全部覆盖。train 每个单元为 18 单轮、3 个 assistant→user、4 个 user→assistant→user；三个 held-out split 每个单元分别为 4 / 1 / 1。三个标签的形状分布在每个 split、每个领域内部完全相同，轮数不能单独区分标签。

每一行由一个具体场景表项产生，不做前后缀装饰扩写。每条有唯一 `id` / `group_id`、来源、AI 合成声明、理由及理由类型。516 个唯一记录场景组并不等于 516 个统计独立的真实业务会话；来源任务类别与编写者仍共享偏差。

三个 split 的实验先验都保持三类等量，修复了 v1 的 train / held-out 类别比例不一致。等量先验也是实验设计，不能称作企业实际流量比例。

## 内容边界

retrieve 覆盖隐含产品能力、授权、组织政策、合同、组织流程和历史原因，也覆盖实时查询后结合组织标准判断的混合需求。skip 覆盖实时状态工具、已经提供完整材料的文本处理、通用企业写作与分析、通用标准和算术。clarify 覆盖未定任务、无法定位的材料、未知对象和多个候选未选定。

新 test 中四个领域各有一组三类对照：末轮完全相同的“接下来该怎么做？”，历史分别是明确的企业流程、通用或材料已齐的任务，以及未选定对象 / 未定任务。十二条均为两轮，但标签依赖历史；不能仅将短续问或两轮 state 标为 clarify。另有三轮企业知识与实时、给定完整文本、无可恢复对象的样本。

本次没有混入 v1 train，也没有使用 v1 validation / calibration / test / challenge 作为新训练样本。已读 v1 原文件只用于排除重复和理解旧数据边界。

## 隔离与重现

- 四个分区共 516 个唯一 id、group、完整 state 和规范化的有历史任务；场景组不跨分区。
- 对全部 v1 1,396 行（四 split 加 challenge）排除了完整 state 与规范化任务精确重用。规范化先统一全角标点，再移除已知装饰及 v1 无内容续问；保留承担指代解析的历史。归一化后 v1 为 132 个任务：80 个主场景与 52 条 challenge。
- v2 跨 split 规范化文本字符相似度最大 0.424，检查阈值 0.900；v2 对 v1 最大 0.481。字符近重复筛查不能证明语义不相关。
- 构建器在临时目录重新生成的四个文件字节与固定数据完全一致。主数据 manifest 的数量、类别分布与各文件 SHA-256 均验证通过。

| Split | SHA-256 |
| --- | --- |
| train | `c7ac2946649e39cc34f087f16887d9da5dbfed0ff36e88e9ade26315da988bae` |
| validation | `b7d553b53f3665f5ef68b5a523ff2e6156f01457061de205b271ec0a344e38b5` |
| calibration | `e5469b26b607eb0a78f0921dc45159e1397b39c612756adbbdf17867a132b910` |
| 新 test | `d76652992b9170a2c271382399b41c8c0d4271e968dd5caec4d2024dabfd2191` |

## 剩余风险与标注歧义

1. **组织词和缺输入词仍与类别相关。** “我们 / 咱们 / 本单位 / 本企业 / 公司 / 内部”至少出现一次的记录分别为 retrieve 129、skip 18、clarify 5（每类 172）；“没 / 未 / 不清楚 / 不知道 / 忘 / 稍后 / 之后再”为 13 / 8 / 73。形状捷径已被约束，措辞、领域、话题捷径仍可能存在。
2. **不是专家验收。** 理由来自明确的合成规则与场景设计，通用理由类型不等于逐条企业事实核查。本数据不提供实际公司制度答案，也不确定某个租户拥有相关文档。
3. **默认企业并不能补足客户对象。** 有些 retrieve 场景用“这家客户 / 这位会员 / 这个托管客户”但没给唯一标识。任务的来源需求与对象可定位性可能冲突，严格按当前 state 可能应先 clarify。已向主流程报告，不能把这些行视为确定无歧义的验收题：
   - train：`technical-retrieve-14/22` 的客户合同、`business-retrieve-12/18` 的会员 / 客户合同，以及 `business-skip-15` 的“这张订单”尤其明显；`technical-retrieve-13` 的当前接口和 `operations-retrieve-13` 的这次故障也有相同默认对象假设。
   - 冻结新 test：`v2-test-technical-retrieve-01`、`v2-test-business-retrieve-01`、`v2-test-operations-retrieve-04`。标注把它们按来源归为 retrieve，但当前历史未唯一指定客户。这项歧义在读取模型结果前发现。保持已冻结 test 原样并披露，不能事后重写标签以增加分数。
4. **数据量与业务覆盖有限。** 每个 held-out 领域 × 标签只有六个场景；手写 AI 场景仍复用产品、政策、文本转换、监控等类别，不能当作来自全新业务分布的独立验收。后续应采集可定位对象、已脱敏且经领域专家标注的真实会话。

本地报告应列出 macro F1、各类召回、混淆矩阵、误 skip 数与覆盖率。将上述有歧义记录单列分析，保留原始固定全集指标，不能只凭 accuracy 宣布适用生产；校准集经验 precision 也不保证生产安全。

结构化复核已保存到 `data-v2/annotation-review.json`，共 11 条（现有 retrieve 10 条、skip 1 条），每条保留原标签并记录问题、无额外客户 / session / 对象上下文时建议 clarify 的条件，以及 `needs_domain_review` 状态。还包括 `v2-train-business-retrieve-06`：其历史提供三年订阅类型，但没有唯一客户或合同。语义复核只依据 state，未读取 v2 预测、错误列表、logits 或评估指标。主流程接受为本轮合成标注噪声风险，固定输入与标签保持不变，不承诺标注无误。

写入复核文件前后，四个数据文件 SHA 与 manifest 完全相同；manifest 本身 SHA-256 为 `e658ffb18e3d8c4a60eb4fe8a9b873cf06dc981d89a4d8916d5c6ce25d342958`。复核记录不进入训练或评估行数。

## 验证证据

专属标准库检查：

```text
python3 -m unittest discover -s tests -p 'test_dataset_v2.py' -v
Ran 11 tests
OK
```

归一化检查器曾在全角冒号经 NFKC 转为半角后漏删前缀。先增加确定性断言“v1 主场景应折叠为 80 个”，确认以 `544 != 80` 失败，再统一归一化前缀后通过。未修改数据来使检查通过。

另以内存副本分别注入完整 state 重复、v1 记录重用和仅 retrieve 增加一轮的形状偏差，三种故障均使对应检查失败；没有写回数据。

项目环境全 suite：

```text
PYTHONPATH=src /Users/wangtao/claude_project/laya-enterprise-router/.venv/bin/python -m unittest discover -s tests -v
Ran 44 tests
OK
```

Starlette 的 httpx TestClient 输出既有弃用警告；未形成测试失败。所有检查均为本地 unit / 数据检查，没有模型 forward、GPU、付费调用或生产证据。
