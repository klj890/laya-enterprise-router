# PUBLIC-CONVERT-V2 研究结论

## 观察结果

第二轮 94 条 XRAG 全部因 layout_truncation 淘汰，AmbigQA 保留 45 个家族；淘汰计数与输入数一致。

## 证据范围

固定 max_len=256、head_max_len=128 的候选 tokenizer 打包检查，不包含模型评分。

## 研究决定

XRAG 继续标记 not_evaluable；后续仅对可打包来源评分，并单独研究长证据输入，不静默截断。

## 限制

XRAG 长文档与当前短路由布局不兼容，不能据零有效家族推断模型能力或企业效果。
