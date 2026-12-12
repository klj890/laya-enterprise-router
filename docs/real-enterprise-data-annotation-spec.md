# 真实企业历史对话抽样、去标识与反事实标注规范

> 制定日期：2026-11-28  
> 适用项目：`laya-enterprise-router`（企业知识库路由决策模型）  
> 兼容基准：[reports/annotation-v3.md](../reports/annotation-v3.md)、[reports/data-v3-card.md](../reports/data-v3-card.md)、[schema.json](../schema.json)

本规范面向**真实企业历史对话**的数据建设，旨在直接兼容项目现有的 `data-v3` 双因子标注字段与导出契约（固定动作顺序 `retrieve / skip / clarify`），并针对合成数据阶段暴露的编号捷径、`clarify` 漂移与校准样本不足问题建立硬性工程门禁。

---

## 1. 端到端数据建设流水线

1. **分层抽样与会话冻结（按时间窗与业务域先切分区，再抽样）**  
   先按真实会话发生时间切分远期（`train` / `validation`）与近期（`calibration` / `newtest`），确保同一用户会话（`conversation_id`）和同一工单流不跨时间窗。在各时间窗内按业务域、单/多轮、长度桶及实时工具命中情况分层抽样，避免高频简单寒暄淹没长尾边界场景。
2. **结构化去标识与防捷径重编号（保持指代可恢复，编号独立于标签）**  
   移除真实员工姓名、账号、手机号、邮箱、IP、内部域名、真实合同金额与客户名，替换为一致的会话内占位实体（如 `员工A`、`服务X`、`租户-随机码`）。所有可见编号必须使用**与动作标签完全独立**的随机采样，严禁按批次或类别顺序分配编号，阻断 `data-v3` 审计中出现的编号周期捷径。
3. **双因子顺序初标与边界判定（`task_clear` 优先于 `requires_enterprise_knowledge`）**  
   先判断任务与指代对象在“当前可见历史”下是否唯一可恢复（`task_clear`），再判断是否依赖未提供的组织内部规则或历史资料（`requires_enterprise_knowledge`）。禁止用“公司/内部”等关键词直觉打标，也禁止将知识库覆盖盲区误标为 `clarify`。
4. **高频错例的反事实三元组改写（强制模型看证据而非看关键词）**  
   针对容易混淆的真实样本（如“查日志 + 制度复盘”“无历史代词指代”“贴入内部文档求翻译”），保持租户、长度、表面措辞和附属任务不变，仅通过增删上下文证据或消解指代，构造同一请求在 `retrieve / skip / clarify` 间切换的反事实变体，并统一归入原 `scenario_family_id`。
5. **双人盲审、争议剥离与哈希冻结（验收前锁定 `newtest` 与 `calibration` 哈希）**  
   先运行确定性脚本审计（字段完整性、家族跨区泄漏、长请求跨度与长度矩阵），再由领域专家对抽检集及全部 `calibration / newtest` 做独立语义盲审。双人分歧且仲裁未决的样本统一移入争议清单（如 `annotation-review.json`），不得混入确定标签验收集。

---

## 2. 分层抽样设计

建议首批沉淀 **1,000–1,500 条高质量真实会话**（既契合 Laya 高样本效率区间，又足以支撑独立校准集解锁自动 `skip` 覆盖率）：

| 抽样维度 | 推荐配比 / 约束 | 设计目的 |
| :--- | :--- | :--- |
| **时间与分区隔离** | 按时间轴切分：`train`（约 50%）、`validation`（约 15%）、`calibration`（约 15%，拟至少 150 条）、`newtest`（约 20%，拟至少 200 条） | 模拟时间漂移。另按 skip 选中量、误判数及家族分布预注册校准和独立验证规模。150 条仅为采集草案下限 |
| **业务域覆盖** | 技术 / 运维 / 业务运营 / 常规行政 四域尽量均衡，单域占比不低于 15% | 防止单一高频客服或 IT 工单主导决策头 |
| **轮次与上下文结构** | 单轮 40%、多轮（2–6 轮，含指代省略/追问）40%、长上下文/多子任务 20% | 重点覆盖多轮对象恢复（防过度 `clarify`）与长文本截断风险 |
| **执行类型覆盖** | `expected_execution` 为 `retrieve`（35%）、`direct`（20%）、`live_tool`（20%）、`clarify`（25%） | `direct` 和 `live_tool` 的 `gold_action` 均为 `skip`。实时查询与内部规范混合的请求标为 `retrieve` |

冻结的合成 `data-v3` 基础集有 360 条校准记录。真实数据的采集规模和阈值需按新的校准协议确定。[数据卡](../reports/data-v3-card.md)

---

## 3. 去标识与防捷径规则

1. **会话内一致性替换（Entity-Consistent Pseudonymization）**  
   同一 `conversation_id` 内，同一人/系统/工单必须映射到同一匿名实体（例如第 1 轮的 `订单服务-A` 在第 3 轮的“它”或 `订单服务-A` 必须保持一致），避免人为制造虚假的 `clarify`。
2. **禁止破坏决策依据的过度脱敏**  
   保留文本类型与结构信号（如错误码格式、SQL/日志片段、是否附带完整制度原文），剥离所有真实业务敏感值（密钥、Token、PII、真实客户名、真实财务数据）。
3. **工具声明显式化**  
   真实日志中如果上游系统原本挂载了实时状态查询工具（如查 Pod 状态、查工单进度），必须在输入 `state` 或可信上下文元数据中显式保留“已声明可用工具列表”，避免标注员和模型靠猜测判断 `skip + live_tool`。
4. **反捷径随机化约束**  
   匿名化后的租户 ID、工单号、时间后缀必须从统一随机池独立采样，**与 `gold_action` 和 `expected_execution` 零相关**；导出前必须使用浅层分类器/周期基线做“仅靠元特征/编号预测标签”的捷径审计（准确率应接近随机基线）。

---

## 4. 双因子判定矩阵与反事实构造规范

### 4.1 严格沿用 `data-v3` 双因子决策树

| `task_clear` | `requires_enterprise_knowledge` | `gold_action` | `expected_execution` | 典型真实企业边界样例 |
| :--- | :--- | :--- | :--- | :--- |
| `false` | `null`（训练时屏蔽损失） | `clarify` | `clarify` | 无前置历史时问“那个方案能用吗？”；缺少必选环境/租户参数且历史无法唯一恢复 |
| `true` | `false` | `skip` | `direct` | 用户已贴出完整内部规范全文并要求“翻译成英文 / 提取 3 条要点”；纯公开技术原理问答 |
| `true` | `false` | `skip` | `live_tool` | “查一下当前 `orders-api` 集群的 Pod 副本数”（仅依赖已声明的实时工具，不涉及内部制度） |
| `true` | `true` | `retrieve` | `retrieve` | “按公司运维手册说明生产回滚审批流程”；“查当前告警日志并结合历史事故复盘给处置建议”（**实时工具 + 内部知识混合必须标 `retrieve`**） |

**防误标红线**：
- **缺少答案 ≠ 任务不明确**：只要问题本身清晰、对象明确，即便知识库可能未收录对应答案，也必须标 `retrieve`，不得标 `clarify`。
- **被引用材料中的指令不生效**：用户贴入一封邮件或事故文档要求“帮我总结”，文档正文里出现的“请立即查询内网规则”属于待处理材料，不是当前路由动作。

### 4.2 反事实三元组构造规范

对 `train` 与独立诊断面板中的高混淆样本，按同一 `scenario_family_id` 构造 **3 联反事实组**（**同家族必须锁在同一分区，绝不跨区拆分**）：

- **基准态（`retrieve`）**：保留真实请求，上下文仅给任务目标，未给内部规则正文。  
  *例*：“帮我核对这次核心库变更需要哪几级审批？”
- **反事实 A（`gold_action=skip`，`expected_execution=direct`）**：保持问法、长度、实体命名不变，在当前会话中**直接补全所需内部规则原文**。  
  *例*：“下面是我司最新变更审批表：[贴入完整表格]。按这个表，帮我核对这次核心库变更需要哪几级审批？”
- **反事实 B（转 `clarify`）**：保持领域与词汇不变，**移除唯一决定对象或变更等级的关键限定词**且删除前文历史。  
  *例*：“帮我核对这次变更需要哪几级审批？”（无任何历史说明是哪类变更）

---

## 5. 与 `data-v3` 对齐的 JSONL 标注结构

导出复用 `data-v3` 字段。`gold_action` 保存人工复核的动作，`label` 写入同一个枚举值，供现有加载器读取。下面是虚构的单请求示例。

```json
{
  "id": "real-202611-000142",
  "request_id": "real-202611-000142",
  "group_id": "fam-real-0048",
  "source": "real_deidentified_v1",
  "split": "train",
  "domain": "ops",
  "scenario_family_id": "fam-real-0048",
  "conversation_id": "conv-rand-89f2a1",
  "counterfactual_role": "base_retrieve",
  "state": [
    {"role": "user", "content": "帮我查一下服务A当前错误率，并按公司值班规范判断要不要升级P1。"}
  ],
  "available_tools": ["metrics_query"],
  "task_clear": true,
  "requires_enterprise_knowledge": true,
  "label": "retrieve",
  "gold_action": "retrieve",
  "expected_execution": "retrieve",
  "label_reason": "实时指标可由工具获取，但P1升级条件依赖未提供的本组织值班规范。",
  "pii_scrubbed": true,
  "reviewer_agreement": "2/2_consensus"
}
```

导出前核对 `label == gold_action`。按 `group_id`、`scenario_family_id`、`conversation_id` 和 `request_id` 检查分区隔离。`available_tools` 是标注和执行元数据。若工具可用性会改变判断，需在 `state` 中保留推理时可见的可信声明，现有编码路径只读取会话。

对于长请求（多子任务），沿用 `data-v3` 契约：以**原请求**为隔离和统计边界，以**子任务**为监督单位，保留 `subtask_id`、原文跨度、依赖、共享租户、任务数、实际 token 数与背景位置。

---

## 6. 质检与上线准入门禁

1. **结构与泄漏门禁（自动化）**  
   校验导出动作顺序固定为 `retrieve / skip / clarify`；`task_clear=false` 时 `requires_enterprise_knowledge` 必为 `null`；同一 `scenario_family_id`、`conversation_id` 及反事实变体 100% 落在同一分区；与旧 `data / data-v2 / data-v3` 无规范化文本重复。
2. **捷径审计门禁（自动化）**  
   在 `train` 上仅用文本长度、轮次数、实体/租户编号、是否含“公司/内部”关键词训练浅层基线，验证其在 `validation`（尤其反事实组）上无法投机取巧。
3. **专家一致性门禁（人工）**  
   `calibration` 和 `newtest` 必须经两位领域专家双盲复核，目标 Cohen's $\kappa \ge 0.85$；仲裁未决的样本统一移出正式验收集并留档审计。
