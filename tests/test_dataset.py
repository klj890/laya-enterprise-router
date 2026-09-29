"""Independent, offline contract and leakage checks for the authored corpus.

These checks use only the standard library.  They do not import the generator,
start training, or infer production accuracy from correlated template variants.
"""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import itertools
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "calibration", "test")
DOMAINS = ("technical", "operations", "business", "general")
LABELS = ("retrieve", "skip", "clarify")
PREFIXES = (
    "请帮我：", "我想了解：", "麻烦处理这个请求：", "你好，",
    "现在的任务是：", "想请教一下：", "请看这个需求：", "需要你协助：", "我的问题是：",
)
CONTINUATIONS = (
    "是的，请继续。", "请按这个要求处理。", "继续回答刚才的问题。", "对，请接着说。",
)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize_content(content):
    """Remove presentation templates, retaining the requested business task."""
    # A greeting can occur both in the authored task and in its decoration.
    # Repeated stripping makes "你好，..." and "请帮我：你好，..." agree.
    while True:
        prefix = next((value for value in PREFIXES if content.startswith(value)), None)
        if prefix is None:
            break
        content = content[len(prefix):]
    suffix = "请简要回答。"
    while content.endswith(suffix):
        content = content[:-len(suffix)]
    return re.sub(r"[\s，。！？：,.!?;:]", "", content)


def task_anchor(row):
    # A continuation must retain its earlier user request.  For the unresolved
    # two-message pattern the only user message remains the latest request.
    return normalize_content(next(
        message["content"] for message in row["state"] if message["role"] == "user"
    ))


class DatasetAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partitions = {split: read_rows(ROOT / "data" / f"{split}.jsonl") for split in SPLITS}
        cls.rows = [row for rows in cls.partitions.values() for row in rows]
        cls.manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
        cls.groups = defaultdict(list)
        for row in cls.rows:
            cls.groups[row["group_id"]].append(row)

    def test_record_contract_and_explicit_synthetic_provenance(self):
        seen_ids = set()
        for split, rows in self.partitions.items():
            self.assertTrue(rows, split)
            for row in rows:
                with self.subTest(row=row.get("id")):
                    self.assertIn(row["domain"], DOMAINS)
                    self.assertIn(row["label"], LABELS)
                    self.assertEqual(row["split"], split)
                    self.assertIsInstance(row["id"], str)
                    self.assertTrue(row["id"])
                    self.assertNotIn(row["id"], seen_ids)
                    seen_ids.add(row["id"])
                    self.assertIsInstance(row["group_id"], str)
                    self.assertTrue(row["group_id"])
                    self.assertEqual(row["source"], "scenario_synthetic_v1")
                    self.assertEqual(row["annotation"], "rule_specified_and_scenario_authored_not_real_customer")
                    self.assertTrue(row["label_reason"])
                    self.assertTrue(row["state"])
                    self.assertEqual(row["state"][-1]["role"], "user")
                    for message in row["state"]:
                        self.assertEqual(set(message), {"role", "content"})
                        self.assertIn(message["role"], {"user", "assistant"})
                        self.assertIsInstance(message["content"], str)
                        self.assertTrue(message["content"].strip())

    def test_manifest_counts_distributions_and_fingerprints(self):
        self.assertTrue(self.manifest["synthetic"])
        self.assertEqual(self.manifest["real_customer_rows"], 0)
        self.assertEqual(self.manifest["rows"], len(self.rows))
        self.assertEqual(self.manifest["scenario_families"], len(self.groups))
        for split, rows in self.partitions.items():
            with self.subTest(split=split):
                self.assertEqual(self.manifest["split_counts"][split], len(rows))
                actual_distribution = Counter(f"{r['domain']}:{r['label']}" for r in rows)
                self.assertEqual(self.manifest["distribution"][split], dict(actual_distribution))
                fingerprint = hashlib.sha256((ROOT / "data" / f"{split}.jsonl").read_bytes()).hexdigest()
                self.assertEqual(self.manifest["sha256"][split], fingerprint)

    def test_each_domain_and_label_has_family_coverage(self):
        for split, rows in self.partitions.items():
            coverage = defaultdict(set)
            for row in rows:
                coverage[row["domain"], row["label"]].add(row["group_id"])
            for domain, label in itertools.product(DOMAINS, LABELS):
                with self.subTest(split=split, domain=domain, label=label):
                    self.assertGreaterEqual(len(coverage[domain, label]), 1)

    def test_group_isolation_and_internal_label_consistency(self):
        for group_id, rows in self.groups.items():
            with self.subTest(group=group_id):
                self.assertEqual(len({row["split"] for row in rows}), 1)
                self.assertEqual(len({row["domain"] for row in rows}), 1)
                self.assertEqual(len({row["label"] for row in rows}), 1)
                self.assertEqual(len({task_anchor(row) for row in rows}), 1)

    def test_complete_states_have_no_exact_duplicates(self):
        seen = {}
        for row in self.rows:
            state = json.dumps(row["state"], ensure_ascii=False, sort_keys=True)
            self.assertNotIn(state, seen, f"Repeated full conversation: {seen.get(state)} / {row['id']}")
            seen[state] = row["id"]

    def test_decorated_task_and_character_near_duplicate_isolation(self):
        # Check the business-bearing text rather than shared greetings and
        # continuation scaffolding.  This is a lexical screen, not proof of
        # semantic independence.  Equal task anchors under different group IDs
        # must fail even when group metadata itself claims isolation.
        representatives = [rows[0] for rows in self.groups.values()]
        seen_anchors = {}
        for row in representatives:
            anchor = task_anchor(row)
            self.assertNotIn(anchor, seen_anchors,
                             f"Same task under different groups: {seen_anchors.get(anchor)} / {row['group_id']}")
            seen_anchors[anchor] = row["group_id"]
        for first, second in itertools.combinations(representatives, 2):
            if first["split"] == second["split"]:
                continue
            similarity = SequenceMatcher(None, task_anchor(first), task_anchor(second), autojunk=False).ratio()
            self.assertLess(similarity, 0.90,
                            f"Cross-split near duplicate ({similarity:.3f}): {first['group_id']} / {second['group_id']}")

    def test_context_continuations_keep_their_grounded_source_label(self):
        for group_id, rows in self.groups.items():
            label = rows[0]["label"]
            single_turn = [row for row in rows if len(row["state"]) == 1]
            contextual = [row for row in rows if len(row["state"]) > 1]
            with self.subTest(group=group_id):
                self.assertTrue(single_turn)
                self.assertTrue(contextual)
                original_tasks = {task_anchor(row) for row in single_turn}
                for row in contextual:
                    self.assertIn(task_anchor(row), original_tasks)
                    roles = [message["role"] for message in row["state"]]
                    if label == "clarify":
                        self.assertEqual(roles, ["assistant", "user"])
                        self.assertIn("请说明具体对象", row["state"][0]["content"])
                    else:
                        self.assertEqual(roles, ["user", "assistant", "user"])
                        self.assertIn(row["state"][-1]["content"], CONTINUATIONS)
                        self.assertEqual(row["label"], single_turn[0]["label"])

    def test_identical_followups_need_both_retrieve_and_skip_history(self):
        followup_labels = defaultdict(set)
        for row in self.rows:
            if len(row["state"]) == 3:
                followup_labels[row["state"][-1]["content"]].add(row["label"])
        self.assertEqual(set(followup_labels), set(CONTINUATIONS))
        for continuation in CONTINUATIONS:
            self.assertEqual(followup_labels[continuation], {"retrieve", "skip"})

    def test_independently_selected_label_boundary_examples(self):
        # Explicitly authored policy probes.  Do not classify by the presence of
        # "内部" or "公司": several supplied-text requests intentionally skip.
        probes = {
            "把给定公司 API 文档句子翻译成英文：请求需要携带令牌。": "skip",
            "将内部错误码表原文‘AC309 表示签名过期’改写成客服易懂的话。": "skip",
            "对照公司容量规范和当前 CPU 指标，给出扩容建议。": "retrieve",
            "读取最新 Pod 日志，并结合内部运行手册诊断报错。": "retrieve",
            "获取当前 Kubernetes 集群的 Pod 状态列表。": "skip",
            "对照公司定价手册和今天的竞品价格制定报价建议。": "retrieve",
            "依据企业培训政策，解释考试费用是否可以报销。": "retrieve",
            "那个额度是多少？": "clarify",
            "照刚才的方式改一下。": "clarify",
        }
        for prompt, label in probes.items():
            matching = [row for row in self.rows if task_anchor(row) == normalize_content(prompt)]
            with self.subTest(prompt=prompt):
                self.assertTrue(matching)
                self.assertEqual({row["label"] for row in matching}, {label})

    def test_schema_keeps_source_need_distinct_from_task_resolution(self):
        schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
        self.assertEqual(set(schema), {"rag_action"})
        question = schema["rag_action"]
        self.assertEqual(question["type"], "choice")
        self.assertEqual(set(question["criteria"]), set(LABELS))
        self.assertIn("结合对话历史", question["instructions"])
        self.assertIn("实时查询", question["criteria"]["retrieve"])
        self.assertIn("用户提供的文本", question["criteria"]["skip"])
        self.assertIn("已有对话历史也不能补足", question["criteria"]["clarify"])

    def test_challenge_is_separate_and_has_complete_label_domain_coverage(self):
        challenge = read_rows(ROOT / "data" / "challenge.jsonl")
        self.assertTrue(challenge)
        corpus_ids = {row["id"] for row in self.rows}
        corpus_groups = set(self.groups)
        corpus_states = {json.dumps(row["state"], ensure_ascii=False, sort_keys=True) for row in self.rows}
        challenge_ids, challenge_groups, challenge_states = set(), set(), set()
        coverage = Counter()
        for row in challenge:
            with self.subTest(row=row["id"]):
                self.assertEqual(row["split"], "challenge")
                self.assertEqual(row["source"], "hand_authored_synthetic_challenge")
                self.assertIn(row["domain"], DOMAINS)
                self.assertIn(row["label"], LABELS)
                self.assertNotIn(row["id"], corpus_ids | challenge_ids)
                self.assertNotIn(row["group_id"], corpus_groups | challenge_groups)
                state = json.dumps(row["state"], ensure_ascii=False, sort_keys=True)
                self.assertNotIn(state, corpus_states | challenge_states)
                self.assertEqual(row["state"][-1]["role"], "user")
                self.assertTrue(row["label_reason"])
                challenge_ids.add(row["id"])
                challenge_groups.add(row["group_id"])
                challenge_states.add(state)
                coverage[row["domain"], row["label"]] += 1
        for domain, label in itertools.product(DOMAINS, LABELS):
            self.assertGreaterEqual(coverage[domain, label], 1)
        # The primary manifest describes only the four corpus splits.
        self.assertNotIn("challenge", self.manifest["split_counts"])
        self.assertNotIn("challenge", self.manifest["sha256"])

    def test_challenge_independent_label_boundary_and_history_probes(self):
        challenge = read_rows(ROOT / "data" / "challenge.jsonl")
        by_latest = defaultdict(list)
        for row in challenge:
            by_latest[row["state"][-1]["content"]].append(row)
        probes = {
            "公司文档摘录：超时默认 60 秒。请原样翻译，不添加内容。": "skip",
            "结合我们上次同类事故的复盘，看看这次 Pod 重启怎么排查。": "retrieve",
            "现在集群 CPU 80%，结合本组织容量红线判断是否扩容。": "retrieve",
            "查当前生产 namespace 的 Pod 重启次数。": "skip",
            "以下接口规范全部给出：POST /ping 返回 pong。为它写一个调用示例。": "skip",
            "这个功能能用吗？": "clarify",
            "这个可以报吗？": "clarify",
            "那专业版呢？": "retrieve",
            "node-02 呢？": "skip",
            "二级代理商呢？": "retrieve",
            "再精简一点。": "skip",
        }
        for prompt, label in probes.items():
            with self.subTest(prompt=prompt):
                self.assertTrue(by_latest[prompt])
                self.assertEqual({row["label"] for row in by_latest[prompt]}, {label})
        contextual = [row for row in challenge if len(row["state"]) > 1]
        self.assertTrue(contextual)
        for row in contextual:
            self.assertEqual([message["role"] for message in row["state"]], ["user", "assistant", "user"])
            self.assertIn(row["label"], {"retrieve", "skip"})

    def test_challenge_has_no_decorated_task_or_character_near_duplicates(self):
        challenge = read_rows(ROOT / "data" / "challenge.jsonl")
        representatives = [rows[0] for rows in self.groups.values()]
        comparisons = itertools.chain(
            itertools.product(challenge, representatives),
            itertools.combinations(challenge, 2),
        )
        for first, second in comparisons:
            first_anchor, second_anchor = task_anchor(first), task_anchor(second)
            self.assertNotEqual(first_anchor, second_anchor,
                                f"Decorated duplicate task: {first['id']} / {second['id']}")
            similarity = SequenceMatcher(None, first_anchor, second_anchor, autojunk=False).ratio()
            self.assertLess(similarity, 0.90,
                            f"Challenge near duplicate ({similarity:.3f}): {first['id']} / {second['id']}")


if __name__ == "__main__":
    unittest.main()
