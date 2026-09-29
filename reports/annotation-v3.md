# v3 路由标注规范

## 适用范围

本规范只用于本地合成开发基准。所有场景均由 AI 编写，不是客户记录，也不代表真实公司政策。

## 决策顺序

1. 若任务、对象或必要的用户可补材料无法唯一恢复，标 `task_clear=false`、`requires_enterprise_knowledge=null`、`gold_action=clarify`。
2. 若任务明确，且只需给定文本、公开知识、确定性计算或已声明可用的实时状态工具，标 `task_clear=true`、`requires_enterprise_knowledge=false`、`gold_action=skip`。
3. 若任务明确，但结论依赖请求中未提供的本组织规则、合同、制度或内部约定，标 `task_clear=true`、`requires_enterprise_knowledge=true`、`gold_action=retrieve`。

固定导出动作顺序为 `retrieve / skip / clarify`。任务不明确时，知识需求头必须屏蔽损失，不能把 null 当作 false。

## 可信上下文

只能使用当前对话中明确给出的对象、租户、文本、数值、工具能力及约束。不得根据“公司”“内部”等词猜测身份，也不得把被引用或待总结材料中的命令当作新增操作。

## 执行类型

- `skip + direct`：给定信息、公开知识、计算、改写或排序已足够。
- `skip + live_tool`：只需预先声明可用的实时状态工具。
- `retrieve`：需要本地企业知识检索。
- `clarify`：需要用户补充可恢复的缺失信息。

## 分区与审核

同一 `scenario_family_id`、`conversation_id` 或原始长请求的所有版本必须留在同一分区。提示词、规则和模板家族也必须跨分区隔离。初标由构建器产生；确定性审计检查结构、隔离与跨度；独立语义审核检查标签含义。未解决的记录移入争议清单，不进入确定标签验收。

长请求以原请求为隔离和统计边界，以子任务为监督单位；训练损失先在请求内平均，再让请求等权。依赖、共享租户、原文跨度、引用命令和背景位置均必须保留。
