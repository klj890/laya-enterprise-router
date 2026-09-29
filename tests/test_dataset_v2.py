"""Offline independent v2 data checks; no training, model load, or network."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "calibration", "test")
DOMAINS = ("technical", "operations", "business", "general")
LABELS = ("retrieve", "skip", "clarify")
FROZEN_NEW_TEST_SHA256 = "d76652992b9170a2c271382399b41c8c0d4271e968dd5caec4d2024dabfd2191"
PREFIXES = (
    "请帮我：", "我想了解：", "麻烦处理这个请求：", "你好，", "现在的任务是：",
    "想请教一下：", "请看这个需求：", "需要你协助：", "我的问题是：",
)
OLD_SCAFFOLDING = {
    "你希望继续处理这个任务吗？", "我可以帮你处理任务，请说明具体对象。",
    "是的，请继续。", "请按这个要求处理。", "继续回答刚才的问题。", "对，请接着说。",
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized_content(content):
    content = unicodedata.normalize("NFKC", content).lower()
    while True:
        # Normalize decorations too: NFKC changes full-width colon/comma to
        # ASCII, so matching the original prefix after NFKC would miss it.
        prefix = next((normalized for part in PREFIXES
                       if content.startswith(normalized := unicodedata.normalize("NFKC", part).lower())), None)
        if prefix is None:
            break
        content = content[len(prefix):]
    while content.endswith("请简要回答。"):
        content = content[:-len("请简要回答。")]
    return re.sub(r"[^\w]", "", content)


def normalized_task(row):
    # Context is part of the task: the same latest question may properly route
    # to different labels. Drop only the known content-free v1 decorations.
    return tuple((message["role"], normalized_content(message["content"]))
                 for message in row["state"] if message["content"] not in OLD_SCAFFOLDING)


def task_text(row):
    return "".join(content for _, content in normalized_task(row))


class DatasetV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partitions = {split: read_rows(ROOT / "data-v2" / f"{split}.jsonl") for split in SPLITS}
        cls.rows = [row for rows in cls.partitions.values() for row in rows]
        cls.manifest = json.loads((ROOT / "data-v2" / "manifest.json").read_text(encoding="utf-8"))
        cls.v1 = [row for path in (ROOT / "data").glob("*.jsonl") for row in read_rows(path)]

    def test_balanced_distinct_scenario_counts(self):
        self.assertEqual(len(self.rows), 516)
        for split, rows in self.partitions.items():
            count = 25 if split == "train" else 6
            self.assertEqual(len(rows), count * 12)
            distribution = Counter((row["domain"], row["label"]) for row in rows)
            self.assertEqual(distribution, Counter({cell: count for cell in itertools.product(DOMAINS, LABELS)}))

    def test_manifest_and_ai_provenance(self):
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["human_expert_verified"])
        self.assertEqual(self.manifest["real_customer_rows"], 0)
        self.assertEqual(self.manifest["v1_rows_mixed"], 0)
        self.assertEqual(self.manifest["rows"], len(self.rows))
        self.assertEqual(self.manifest["scenario_families"], len(self.rows))
        for split, rows in self.partitions.items():
            self.assertEqual(self.manifest["split_counts"][split], len(rows))
            self.assertEqual(self.manifest["distribution"][split], dict(Counter(f"{row['domain']}:{row['label']}" for row in rows)))
            self.assertEqual(self.manifest["sha256"][split], hashlib.sha256((ROOT / "data-v2" / f"{split}.jsonl").read_bytes()).hexdigest())
        for row in self.rows:
            self.assertEqual(row["source"], "ai_authored_natural_scenario_v2")
            self.assertEqual(row["annotation"], "ai_scenario_label_not_human_expert_or_customer")
            self.assertTrue(row["label_reason"].strip())
            self.assertTrue(row["reason_type"].strip())

    def test_unique_groups_ids_full_states_and_grounded_tasks(self):
        ids, groups, states, tasks = set(), set(), set(), set()
        for row in self.rows:
            state = json.dumps(row["state"], ensure_ascii=False, sort_keys=True)
            for value, seen, description in (
                (row["id"], ids, "id"), (row["group_id"], groups, "group"),
                (state, states, "state"), (normalized_task(row), tasks, "grounded task"),
            ):
                self.assertNotIn(value, seen, f"Repeated {description}: {row['id']}")
                seen.add(value)
            self.assertEqual(row["id"], row["group_id"])

    def test_no_exact_or_normalized_task_reuse_from_any_v1_split(self):
        old_states = {json.dumps(row["state"], ensure_ascii=False, sort_keys=True) for row in self.v1}
        old_tasks = {normalized_task(row) for row in self.v1}
        old_ids = {row["id"] for row in self.v1}
        for row in self.rows:
            self.assertNotIn(row["id"], old_ids)
            self.assertNotIn(json.dumps(row["state"], ensure_ascii=False, sort_keys=True), old_states)
            self.assertNotIn(normalized_task(row), old_tasks, row["id"])

    def test_v1_decorations_collapse_before_reuse_screen(self):
        main_v1 = [row for row in self.v1 if row["split"] in SPLITS]
        self.assertEqual(len({normalized_task(row) for row in main_v1}), 80)

    def test_cross_partition_character_near_duplicate_screen(self):
        for first, second in itertools.combinations(self.rows, 2):
            if first["split"] == second["split"]:
                continue
            similarity = SequenceMatcher(None, task_text(first), task_text(second), autojunk=False).ratio()
            self.assertLess(similarity, 0.90,
                            f"Cross-split character near duplicate ({similarity:.3f}): {first['id']} / {second['id']}")

    def test_multi_turn_coverage_and_identical_shape_counts_for_labels(self):
        for split, rows in self.partitions.items():
            by_cell = defaultdict(list)
            for row in rows:
                by_cell[row["domain"], row["label"]].append(row)
            for cell, records in by_cell.items():
                self.assertGreaterEqual(sum(len(row["state"]) > 1 for row in records) / len(records), 0.25, (split, cell))
            for domain in DOMAINS:
                domain_shapes = [Counter(len(row["state"]) for row in by_cell[domain, label]) for label in LABELS]
                self.assertEqual(domain_shapes[0], domain_shapes[1], (split, domain))
                self.assertEqual(domain_shapes[1], domain_shapes[2], (split, domain))
            label_shapes = [Counter(len(row["state"]) for row in rows if row["label"] == label) for label in LABELS]
            self.assertEqual(label_shapes[0], label_shapes[1], split)
            self.assertEqual(label_shapes[1], label_shapes[2], split)
            for row in rows:
                self.assertIn([message["role"] for message in row["state"]],
                              [["user"], ["assistant", "user"], ["user", "assistant", "user"]])
                self.assertEqual(row["state"][-1]["role"], "user")
                self.assertEqual(row["scenario_latest_request"], row["state"][-1]["content"])
                self.assertTrue(all(message["content"].strip() for message in row["state"]))

    def test_same_short_question_uses_history_for_all_three_labels(self):
        matches = [row for row in self.partitions["test"] if row["state"][-1]["content"] == "接下来该怎么做？"]
        self.assertEqual(len(matches), 12)
        for domain in DOMAINS:
            domain_rows = [row for row in matches if row["domain"] == domain]
            self.assertEqual({row["label"] for row in domain_rows}, set(LABELS))
            self.assertTrue(all(len(row["state"]) == 2 for row in domain_rows))
            self.assertEqual(len({normalized_task(row) for row in domain_rows}), 3)

    def test_independent_label_boundary_probes(self):
        by_latest = {row["state"][-1]["content"]: row for row in self.rows}
        probes = {
            "咱们移动端的离线草稿换手机后还能找回来吗？": "retrieve",
            "查一下当前接口的调用量，再对照我们套餐里的月度限额算剩余额度。": "retrieve",
            "列出仓库里目前还没合并的 pull request 标题。": "skip",
            "给定协议只有两条：长度固定为四字节，大端无符号整数。请写解码函数。": "skip",
            "给一个不依赖公司组件库的 HTML 表单增加必填校验。": "skip",
            "就按截图里的红字修一下。": "clarify",
            "把那个方案写成示例代码吧。": "clarify",
            "我们的会议设备在没有互联网的房间里还能做实时字幕吗？": "retrieve",
            "再按我们售卖的服务等级，判断是否需要赔付。": "retrieve",
            "给我生成三条合法的 JSON 示例。": "skip",
            "给那个增加一次上门服务。": "clarify",
            "按我们假期奖励办法，还能申请一天公益假吗？": "retrieve",
        }
        for prompt, label in probes.items():
            with self.subTest(prompt=prompt):
                self.assertIn(prompt, by_latest)
                self.assertEqual(by_latest[prompt]["label"], label)

    def test_test_design_remains_frozen_before_v2_training(self):
        self.assertEqual(hashlib.sha256((ROOT / "data-v2" / "test.jsonl").read_bytes()).hexdigest(), FROZEN_NEW_TEST_SHA256)

    def test_builder_reproduces_fixed_data_offline(self):
        sys.path.insert(0, str(ROOT / "src"))
        builder = importlib.import_module("enterprise_router.dataset_v2")
        with tempfile.TemporaryDirectory(prefix="router-v2-reproduction-") as output:
            manifest = builder.build(Path(output))
            self.assertEqual(manifest["sha256"], self.manifest["sha256"])
            for split in SPLITS:
                self.assertEqual((Path(output) / f"{split}.jsonl").read_bytes(),
                                 (ROOT / "data-v2" / f"{split}.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
