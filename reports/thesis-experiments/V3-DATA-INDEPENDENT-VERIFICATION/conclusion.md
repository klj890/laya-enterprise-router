# V3-DATA-INDEPENDENT-VERIFICATION 研究结论

## 观察结果

独立 tester 实际运行 34/34 测试通过；2,240 行中跨 split canonical 重复为 0，18/18 个 split×末轮模板均含三种 keep 动作，guard 4/4 通过。

## 证据范围

当前 V3 数据、磁盘与确定性重建一致性、负对照、外部 open/os.open 和复现路径静态检查。

## 研究决定

通过 structural-v3 数据结构验收，继续正在运行的模型实验；保留 split 内 challenge/template 一一对应作为 P2 限制。

## 限制

未评估人工语义质量或模型效果；560 个家族仍 pending_human。tester 未执行会写目录的复现脚本，主流程已另行执行并确认逐字节一致。
