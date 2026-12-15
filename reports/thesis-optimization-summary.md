# 企业 RAG 三路路由研究优化阶段总结

本文件仅汇总优化阶段已保存实验；最终验收、生产准入和真实企业效果需由相应证据另行确认。

## 当前证据

| 实验 | 状态 | 已保存观察结果 |
|---|---|---|
| `API-SMOKE` | completed | run-3 常驻 MPS 服务通过 /health、三条 /route 和空状态 422 检查；两次原始 skip 由保守策略回退 retrieve，一次原始 retrieve。 |
| `DEV-CALIBRATION-E1-SEED17-V3` | completed | 开发交叉拟合完成：NLL 1.7357→1.1599，ECE 0.3635→0.1750；温度后策略正确 48/320，abstain 156，未通过门槛 4 项。 |
| `DEV-CALIBRATION-E1-SEED42-V3` | completed | 开发交叉拟合完成：NLL 1.6268→1.1519，ECE 0.3149→0.1372；温度后策略正确 55/320，abstain 164，未通过门槛 4 项。 |
| `DEV-CALIBRATION-E1-SEED73-V3` | completed | 开发交叉拟合完成：NLL 1.5505→1.1357，ECE 0.2953→0.1138；温度后策略正确 55/320，abstain 163，未通过门槛 4 项。 |
| `DEV-CALIBRATION-E2-SEED17-V3` | completed | 开发交叉拟合完成：NLL 1.0723→1.0180，ECE 0.1101→0.0782；温度后策略正确 90/320，abstain 152，未通过门槛 4 项。 |
| `DEV-CALIBRATION-E2-SEED42-V3` | completed | 开发交叉拟合完成：NLL 0.9837→0.9690，ECE 0.0583→0.0480；温度后策略正确 134/320，abstain 90，未通过门槛 4 项。 |
| `DEV-CALIBRATION-E2-SEED73-V3` | completed | 开发交叉拟合完成：NLL 1.0801→1.0159，ECE 0.1398→0.0711；温度后策略正确 65/320，abstain 212，未通过门槛 4 项。 |
| `DEV-CALIBRATION-FROZEN-SEED17-V3` | completed | 开发交叉拟合完成：NLL 2.6342→1.2408，ECE 0.4306→0.1674；温度后策略正确 78/320，abstain 96，未通过门槛 4 项。 |
| `DEV-CALIBRATION-FROZEN-SEED42-V3` | completed | 开发交叉拟合完成：NLL 2.4895→1.2223，ECE 0.4416→0.1777；温度后策略正确 72/320，abstain 107，未通过门槛 4 项。 |
| `DEV-CALIBRATION-FROZEN-SEED73-V3` | completed | 开发交叉拟合完成：NLL 2.0559→1.1622，ECE 0.3736→0.1323；温度后策略正确 85/320，abstain 108，未通过门槛 4 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED17-V3` | completed | 开发交叉拟合完成：NLL 2.0730→1.1594，ECE 0.3086→0.0800；温度后策略正确 112/320，abstain 44，未通过门槛 5 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED42-V3` | completed | 开发交叉拟合完成：NLL 2.5355→0.9933，ECE 0.3205→0.0463；温度后策略正确 155/320，abstain 43，未通过门槛 6 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED73-V3` | completed | 开发交叉拟合完成：NLL 1.8580→1.0242，ECE 0.3437→0.0977；温度后策略正确 87/320，abstain 149，未通过门槛 4 项。 |
| `FINAL-REGRESSION-V4` | completed | 最终开发回归执行 695 项，通过 692 项，跳过 3 项；失败和错误为空，保留输入访问为空。 |
| `PERFORMANCE-V3` | completed | 统一性能测量完成；最低短请求热 P95 为 e1=53.05 ms。 |
| `PROTOCOL` | completed | 已冻结 v4 数据规模、三种子结构比较、E3 同起点 900 步配对和开发校准协议。 |
| `PUBLIC-CONVERT-V1` | completed | 首轮公开转换中，XRAG 有效家族为 0，AmbigQA 有效家族为 45；XRAG 任意前 100 行主要为德语。 |
| `PUBLIC-CONVERT-V2` | completed | 第二轮 94 条 XRAG 全部因 layout_truncation 淘汰，AmbigQA 保留 45 个家族；淘汰计数与输入数一致。 |
| `PUBLIC-E2-SEED42-V3` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-FETCH` | completed | XRAG 与 AmbigQA 各获取并固定 100 条源记录；XRAG 使用原始 JSONL 流式前缀读取，AmbigQA 使用 rows API。 |
| `PUBLIC-FETCH-V2` | completed | XRAG 扫描 4,332 行并筛选中文单文档记录，去重后为 94 条；AmbigQA 为 100 条。XRAG 6 个重复 ID 均按 corrected 优先处理。 |
| `PUBLIC-RUN3` | completed | run-3 在 45 个 AmbigQA 家族中整组全对 3 个；原问澄清命中 5/45，消歧后可接受动作命中 37/45。XRAG 因布局截断保持不可评估。 |
| `PUBLIC-UNFROZEN-SEED17-V3` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `RAG-E2E-V4` | completed | 六臂本地 RAG 对照已完成；最高答案正确率为 oracle=65.62%，oracle 为 65.62%，oracle 实际检索 64 次。 |
| `RAG-SMOKE` | completed | Text2Vec 在 mps 上完成真实检索与证据渲染；首条请求 top-3 命中所需文档为 False，最终状态为 unfinished。 |
| `V3-DATA-INDEPENDENT-VERIFICATION` | completed | 独立 tester 实际运行 34/34 测试通过；2,240 行中跨 split canonical 重复为 0，18/18 个 split×末轮模板均含三种 keep 动作，guard 4/4 通过。 |
| `V3-FINAL-INDEPENDENT-VERIFICATION` | completed | 独立 tester 复算结构、解冻、RAG、校准、公开和性能证据，未发现 P0/P1；77 个目录当时均通过完整性审计，16/16 聚焦测试通过。 |
| `V3-STRUCTURE-INDEPENDENT-REVIEW` | completed | 独立 reviewer 未发现新 P0，确认 V3 跨分区结构克隆已消除、结构数值一致、完整因子化计时与复现根目录有效；两项 Important 已由主流程修复。 |
| `V4-DATA-V3` | completed | v4 共 560 个家族、2,240 条请求；每个家族包含同末轮三种历史动作和一个干扰保持项。训练家族四折末轮标点基线为 30.50%，角色序列基线为 33.50%。 |
| `V4-STRUCTURE-V3` | completed | E1/E2 三个种子已完成。validation NLL 选择了 E2；E2-E1 配对准确率差为 0.0792，95% 区间为 [0.0198, 0.1354]。 |
| `V4-UNFREEZE-V3` | completed | 三个同起点、同 900 步配对已完成。解冻减冻结的准确率差为 0.0865，95% 区间为 [0.0437, 0.1271]；NLL 差为 0.1211。 |

## 缺陷历史与替代结果

以下结果保留用于审计研究过程，不得用于当前模型效果结论；替代口径见台账和各 V2/V3 结论。

| 实验 | 状态 | 历史观察结果 |
|---|---|---|
| `CANDIDATE-SMOKE` | completed | unfrozen17 通过真实 E3 重载验证：320 条 validation、NLL 0.036981、6 个目标 tensor 全变、132 个其余冻结 tensor 不变、logits 有限。 |
| `DEV-CALIBRATION-E1-SEED42` | completed | 开发交叉拟合完成：NLL 0.1456→0.1217，ECE 0.0167→0.0111；温度后策略正确 311/320，abstain 0，未通过门槛 1 项。 |
| `DEV-CALIBRATION-E1-SEED73` | completed | 开发交叉拟合完成：NLL 0.1963→0.1482，ECE 0.0138→0.0209；温度后策略正确 309/320，abstain 0，未通过门槛 1 项。 |
| `DEV-CALIBRATION-E2-SEED17` | completed | 开发交叉拟合完成：NLL 0.0059→0.0078，ECE 0.0040→0.0037；温度后策略正确 319/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-E2-SEED42` | completed | 开发交叉拟合完成：NLL 0.0026→0.0005，ECE 0.0024→0.0005；温度后策略正确 320/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-E2-SEED73` | completed | 开发交叉拟合完成：NLL 0.0157→0.0215，ECE 0.0034→0.0011；温度后策略正确 319/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-E2-SEED73-V2` | completed | 开发交叉拟合完成：NLL 0.2689→0.2550，ECE 0.0244→0.0382；温度后策略正确 296/320，abstain 1，未通过门槛 1 项。 |
| `DEV-CALIBRATION-FROZEN-SEED17` | completed | 开发交叉拟合完成：NLL 0.2488→0.1361，ECE 0.0241→0.0221；温度后策略正确 309/320，abstain 0，未通过门槛 1 项。 |
| `DEV-CALIBRATION-FROZEN-SEED17-V2` | completed | 开发交叉拟合完成：NLL 0.5588→0.2836，ECE 0.0674→0.0336；温度后策略正确 291/320，abstain 1，未通过门槛 2 项。 |
| `DEV-CALIBRATION-FROZEN-SEED42` | completed | 开发交叉拟合完成：NLL 0.1246→0.1031，ECE 0.0131→0.0098；温度后策略正确 315/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-FROZEN-SEED42-V2` | completed | 开发交叉拟合完成：NLL 0.5775→0.2382，ECE 0.0665→0.0267；温度后策略正确 296/320，abstain 0，未通过门槛 2 项。 |
| `DEV-CALIBRATION-FROZEN-SEED73` | completed | 开发交叉拟合完成：NLL 0.2439→0.1237，ECE 0.0242→0.0228；温度后策略正确 310/320，abstain 0，未通过门槛 1 项。 |
| `DEV-CALIBRATION-FROZEN-SEED73-V2` | completed | 开发交叉拟合完成：NLL 0.4430→0.2241，ECE 0.0486→0.0362；温度后策略正确 299/320，abstain 0，未通过门槛 1 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED17` | completed | 开发交叉拟合完成：NLL 0.0685→0.0658，ECE 0.0139→0.0146；温度后策略正确 315/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED17-V2` | completed | 开发交叉拟合完成：NLL 0.1041→0.0824，ECE 0.0148→0.0138；温度后策略正确 314/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED42` | completed | 开发交叉拟合完成：NLL 0.0028→0.0004，ECE 0.0027→0.0004；温度后策略正确 320/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED42-V2` | completed | 开发交叉拟合完成：NLL 0.1250→0.0975，ECE 0.0257→0.0141；温度后策略正确 309/320，abstain 1，未通过门槛 0 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED73` | completed | 开发交叉拟合完成：NLL 0.0214→0.0164，ECE 0.0122→0.0071；温度后策略正确 318/320，abstain 0，未通过门槛 0 项。 |
| `DEV-CALIBRATION-UNFROZEN-SEED73-V2` | completed | 开发交叉拟合完成：NLL 0.1072→0.0797，ECE 0.0188→0.0235；温度后策略正确 312/320，abstain 0，未通过门槛 0 项。 |
| `FINAL-REGRESSION` | completed | 最终隔离回归 676 项通过、3 项跳过，未发现失败或封存分区访问。 |
| `FINAL-REGRESSION-V2` | completed | 隔离回归执行 681 项，通过 678 项，跳过 3 项；失败和错误均为空，保留分区访问为空。 |
| `FINAL-REGRESSION-V3` | completed | 最终开发回归执行 694 项，通过 691 项，跳过 3 项；失败和错误为空，保留输入访问为空。 |
| `PERFORMANCE` | completed | 统一性能测量完成；最低短请求热 P95 为 unfrozen17=47.24 ms。 |
| `PERFORMANCE-V2` | completed | 统一性能测量完成；最低短请求热 P95 为 unfrozen17=54.16 ms。 |
| `PUBLIC-DIAGNOSTICS` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-E1-SEED42` | completed | E1 seed42 在 45 个 AmbigQA 家族中整组全对 2 个；原问澄清命中 6/45，消歧后可接受动作命中 36/45。 |
| `PUBLIC-E2-SEED42` | completed | E2 seed42 在 45 个 AmbigQA 家族中整组全对 2 个；原问澄清命中 10/45，消歧后可接受动作命中 27/45。 |
| `PUBLIC-E2-SEED73-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-FROZEN-SEED17-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-FROZEN-SEED42` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-FROZEN-SEED73` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-FROZEN-SEED73-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED17` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED17-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED42` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED42-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED73` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `PUBLIC-UNFROZEN-SEED73-V2` | completed | 公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 {"AmazonScience/XRAG": 0, "sewon/ambig_qa": 45} |
| `RAG-E2E` | completed | 六臂本地 RAG 对照已完成；最高答案正确率为 oracle=65.62%，oracle 为 65.62%，oracle 实际检索 64 次。 |
| `RAG-E2E-V2` | completed | 六臂本地 RAG 对照已完成；最高答案正确率为 oracle=65.62%，oracle 为 65.62%，oracle 实际检索 64 次。 |
| `RAG-E2E-V3` | completed | 六臂本地 RAG 对照已完成；最高答案正确率为 oracle=65.62%，oracle 为 65.62%，oracle 实际检索 64 次。 |
| `RAG-LAZY-SMOKE` | completed | 六臂本地 RAG 对照已完成；最高答案正确率为 oracle=65.62%，oracle 为 65.62%，oracle 实际检索 64 次。 |
| `V4-DATA` | completed | v4 共 560 个家族、2,240 条请求；每个家族包含同末轮三种历史动作和一个干扰保持项。训练家族四折末轮标点基线为 45.75%，角色序列基线为 33.50%。 |
| `V4-DATA-V2` | completed | v4 共 560 个家族、2,240 条请求；train、validation、calibration 使用不相交业务主题池，归一化全文重复检查通过。每个家族包含同末轮三种历史动作和一个干扰保持项。训练家族四折末轮标点基线为 45.75%，角色序列基线为 33.50%。 |
| `V4-STRUCTURE` | completed | E1/E2 三个种子已完成。validation NLL 选择了 E2；E2-E1 配对准确率差为 0.0396，95% 区间为 [0.0250, 0.0563]。 |
| `V4-STRUCTURE-V2` | completed | E1/E2 三个种子已完成。validation NLL 选择了 E2；E2-E1 配对准确率差为 0.1187，95% 区间为 [0.0844, 0.1531]。 |
| `V4-UNFREEZE` | completed | 三个同起点、同 900 步配对已完成。解冻减冻结的准确率差为 0.0229，95% 区间为 [0.0094, 0.0375]；NLL 差为 -0.1251。 |
| `V4-UNFREEZE-V2` | completed | 三个同起点、同 900 步配对已完成。解冻减冻结的准确率差为 0.0708，95% 区间为 [0.0479, 0.0958]；NLL 差为 -0.3002。 |

## 证据边界

- 待人工复核计数（按各实验协议口径）：2240，状态为 `pending_human`。
- 短测试在优化阶段保持封存；公开诊断只作为限定能力代理。
- 确定性 RAG 渲染结果不代表开放式 LLM 生成质量。
- 每项实验的详细证据范围、研究决定和限制见各自 `conclusion.md`。

## 下一轮建议

优先处理开发验证与公开诊断之间的分布差异、检索漏档、跨种子校准波动及未通过的风险门槛；新实验继续执行相同的测试隔离和结论保存协议。
