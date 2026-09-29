# v3 数据确定性审核

状态：通过。

本报告只证明数量、隔离、字段、跨度、依赖文本和长度矩阵；不等于领域专家语义验收。

基础数据：{'train': 1200, 'validation': 240, 'calibration': 360, 'test': 600}。
长请求：{'train': 200, 'validation': 80, 'calibration': 80, 'test': 240}。

基础规则家族跨分区重叠：{'train/validation': 0, 'train/calibration': 0, 'train/test': 0, 'validation/calibration': 0, 'validation/test': 0, 'calibration/test': 0}。
基础模板家族跨分区重叠：{'train/validation': 0, 'train/calibration': 0, 'train/test': 0, 'validation/calibration': 0, 'validation/test': 0, 'calibration/test': 0}。
长任务正文跨分区规范化重叠：{'train/validation': 0, 'train/calibration': 0, 'train/test': 0, 'validation/calibration': 0, 'validation/test': 0, 'calibration/test': 0}。
长任务prompt family跨分区重叠：{'train/validation': 0, 'train/calibration': 0, 'train/test': 0, 'validation/calibration': 0, 'validation/test': 0, 'calibration/test': 0}。
结构错误数：0。

词汇出现统计保留在JSON中，用于揭示潜在标签捷径；即使本审核通过，仍须独立语义复核。
