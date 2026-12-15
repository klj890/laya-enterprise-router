# 独立验证结论

**structural-v3 针对旧式跨分区结构克隆的修复通过验证。**  
在当前 `data-v4` 的 2,240 行开发数据中，屏蔽主题、对象及分区 ID 后，**未发现跨 split canonical 重复，也未发现 keep 的 final template 唯一决定动作**。未发现 P0/P1 缺陷；有一项 P2 的 split 内结构耦合残留。

## 1. 指定单元测试

实际执行：

```bash
PYTHONPATH=src .venv/bin/python -m unittest \
  tests.test_thesis_v4 tests.test_thesis_evidence tests.test_thesis_performance -v
```

结果：

```text
Ran 34 tests in 2.490s
OK
```

即 **34/34 通过，0 失败、0 错误**。其中包括 canonical 克隆拒绝、分区 recipe 解耦、keep 模板非唯一、外部路径及 `os.open` guard 等测试。

## 2. 独立跨分区结构检查

使用只读内联 Python：

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
# 读取 data-v4/{train,validation,calibration}.jsonl；
# 独立实现 NFKC + casefold + alphanumeric canonicalization；
# 屏蔽 business_topic、OBJ/ALT-[TVK]-编号及残余分区编号；
# 与 build_partitions() 逐行比较，并统计跨 split 重复。
PY
```

关键结果：

```text
DISK_EQUALS_REBUILD {'train': 1600, 'validation': 320, 'calibration': 320}
CANONICAL {
  "rows": 2240,
  "unique_keys": 148,
  "cross_split_duplicate_keys": 0,
  "cross_split_duplicate_rows": 0
}
STRUCTURAL_CHECKS_PASS 4/4
```

`148` 个 canonical 键说明 split 内仍有大量模板复用，但**没有任何键横跨两个 split**。三个数据文件也与 manifest 哈希及确定性重建完全一致。

另做内存负对照：把 train 对话替换主题和对象 ID 后克隆到 validation，独立 canonical 键相同，正式审计稳定报错：

```text
NEGATIVE_CONTROL_PASS ValueError Duplicate canonical structure across partitions
```

因此“0 重复”不是检查恒真或漏报造成的结果。

## 3. 同 family_index 解耦与 keep 唯一性

对每对 split 的共同 `(domain, family_index)` 进行比较；每对有 **80 个家族、320 组四角色 history wording**：

| Split 对 | challenge 相同 | keep_source 相同 | final template 相同 | history wording 相同 |
|---|---:|---:|---:|---:|
| train / validation | 0/80 | 0/80 | 0/80 | 0/320 |
| train / calibration | 0/80 | 0/80 | 0/80 | 0/320 |
| validation / calibration | 0/80 | 0/80 | 0/80 | 0/320 |

keep 子集使用**实际末轮文本替换主题后得到模板**，而非信任元数据：

- 每个 split 均有 6 个模板。
- **18/18 个 split×模板组合都同时出现 `retrieve`、`skip`、`clarify` 三种 gold action。**
- 因而 final template → gold_action **不是唯一映射**。

## 4. Guard 与 reproduce

Guard 通过独立子进程实际触发：

```text
external_builtin_open PASS
external_os_open PASS
reserved_test_os_open_before_read PASS
development_open_control PASS
GUARD_CHECKS_PASS 4/4
```

外部 `data-public-diagnostics-v2` 路径的内建 `open` 和 `os.open` 均抛出 `PermissionError: Reserved research input`，且先于文件读取/不存在错误；开发文件打开对照正常。

`V4-DATA-V3/reproduce.sh` 静态核对结果：

```text
build_output = .../data-v4-REPLAY
audit_data_dir = .../data-v4-REPLAY
audit_output = .../reports/thesis-experiments/V4-DATA-V3-REPLAY/result.json
REPRODUCE_STATIC_CHECKS_PASS 3/3
```

四个证据文件哈希及当前数据/manifest 哈希均匹配。为遵守只读要求，**未实际执行会创建 REPLAY 目录的 reproduce.sh**。

## 缺陷与限制

- **P0：无。**
- **P1：无。**
- **P2：split 内 challenge 与 final template 仍固定一一对应。** 两者都由 `recipe % 6` 派生；每个 split 只有 6 个 challenge/template 配对，`templates_per_challenge=[1]`。不过三个 split 的配对集合两两交集均为 **0**，keep 标签也不被模板唯一决定，所以这不构成当前跨分区克隆或标签捷径，只是模板多样性和语义耦合风险。

**最终判断：旧 V2 的跨分区同模结构克隆在当前数据上已被确定性消除，可以通过本次 structural-v3 数据结构验收。** 该结论不覆盖人工语义质量、模型泛化或训练效果；560 个家族仍为 `pending_human`。全程未编辑文件、未启动训练或 MPS 任务，也未读取 `data-v3/test.jsonl` 或 challenge 数据。