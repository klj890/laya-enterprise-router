"""Development diagnostics only. Download URLs, authors and licensing in reports/r32-public.md."""

from r31_coverage import group, require, sha, digest, save, EV
from pathlib import Path
import hashlib
import zipfile
import json
import re
import unicodedata
from collections import Counter

BASE = Path("/private/tmp")
FILE = BASE / "r32_public_eval.jsonl"


def archive(k, end, h, member):
    p = BASE / f"r32-{k}.zip"
    require(sha(p) == h, k)
    with zipfile.ZipFile(p) as z:
        raw = z.read(end)
    require(hashlib.sha256(raw).hexdigest() == member, k + " member")
    return json.loads(raw)


def row(k, i, f, q, h, a):
    return dict(
        id=k + "-" + str(i),
        family=k + "-" + digest(f)[:20],
        split="external",
        domain=k,
        stratum=k,
        history=h,
        tasks=[dict(q=q, action=a, execution="direct" if a == "skip" else a)],
    )


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def sharc():
    source = archive(
        "sharc",
        "sharc1-official/json/sharc_dev.json",
        "72dca3f4f3ba73b1d796b40e952a80d53cd2011ef90b2168b8bcaa818f5edd1e",
        "0eec74dd58bedab89d52eb1cc9eb0282196c890c49fad72fd31d7682e15b590b",
    )

    def visible(r):
        return tuple(
            normalize(x)
            for x in [
                r["snippet"],
                r["question"],
                r["scenario"],
                *[
                    y
                    for a in r["history"]
                    for y in (a["follow_up_question"], a["follow_up_answer"])
                ],
            ]
        )

    def key(r):
        return tuple(
            r[k] for k in ("source_url", "tree_id", "snippet", "question", "scenario")
        )

    g = group(source, visible)
    rows = [
        min(v, key=lambda r: r["utterance_id"])
        for v in g.values()
        if len({normalize(r["answer"]) for r in v}) == 1
    ]
    parents = {
        (*key(r), r["answer"]): r
        for r in rows
        if not r["history"] and r["answer"].strip().endswith("?")
    }
    result = {}
    edges = []
    for r in rows:
        if len(r["history"]) != 1 or normalize(r["answer"]) not in ("yes", "no"):
            continue
        p = parents.get((*key(r), r["history"][0]["follow_up_question"]))
        if not p:
            continue
        ids = []
        for a, action in ((p, "clarify"), (r, "skip")):
            h = "\n".join(
                [a["snippet"], a["scenario"]]
                + [
                    b["follow_up_question"] + "\n" + b["follow_up_answer"]
                    for b in a["history"]
                ]
            ).strip()
            rec = row(
                "sharc", a["utterance_id"], a["source_url"], a["question"], h, action
            )
            ids.append(rec["id"])
            result[rec["id"]] = rec
        edges.append(ids)
    require(len(edges) == 272 and len(result) == 465, (len(edges), len(result)))
    return result, edges


def risa():
    data = archive(
        "risa",
        "task5-data-Unified-generative-ellipsis-and-coreference-resolution/all_dev600.json",
        "9ea1107e1503e9f6adcf62d593880b53405f269e5212a2d4585210738cd79991",
        "a37ae4e1def61e9598803383c53358102569e700d2cd88df8a153631ef8601ca",
    )
    result = {}
    edges = []
    seen = set()
    for d in data:
        for prev, r in zip(d["dial"], d["dial"][1:]):
            u = r["usr"]
            if "指代" not in u["phenomena"]:
                continue
            s, c, h = [
                "".join(t.split())
                for t in (
                    u["transcript"],
                    u["transcript_complete"],
                    prev["sys"]["sent"],
                )
            ]
            # Strict prefix substitution, literal referent in the immediately preceding reply.
            m = re.fullmatch(
                r"(?:它|这家(?:酒店|餐厅|饭店|宾馆)?|这个(?:景点|酒店|餐厅)?|那家(?:酒店|餐厅)?)(.{3,})",
                s,
            )
            if not m or not c.endswith(m[1]) or s in seen:
                continue
            obj = c[: -len(m[1])]
            if not (
                2 <= len(obj) <= 14
                and h.count(obj) == 1
                and obj not in s
                and len(h) <= 42
            ):
                continue
            if re.search("还有|或者|分别|以及|两家|另一|[、;；]|和|还是|[0-9]{6}", h):
                continue
            seen.add(s)
            q = (
                "根据对话把这句话改写成不依赖前文的问句，对象不明请先确认。原话是“"
                + s
                + "”"
            )
            ids = []
            for j, (ctx, act) in enumerate((("", "clarify"), (h, "skip"))):
                rec = row(
                    "risa",
                    f"{d['dialogue_id']}-{r['turn']}-{j}",
                    d["goal_id"],
                    q,
                    ctx,
                    act,
                )
                result[rec["id"]] = rec
                ids.append(rec["id"])
            edges.append(ids)
    return result, edges


def main():
    from transformers import AutoTokenizer
    from run_context_applicability import states, MODEL
    from laya.common import serialize_state

    tok = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    output = []
    stats = {}
    for fn in (sharc, risa):
        rows, pairs = fn()

        def tokens(r):
            h, q = r["history"], r["tasks"][0]["q"]
            return len(
                tok(serialize_state(states(*([h, q] if h else [q]))["state"]))[
                    "input_ids"
                ]
            )

        sizes = {i: tokens(r) for i, r in rows.items()}
        accepted = [p for p in pairs if max(sizes[i] for i in p) <= 256]
        unique = sorted({i for p in accepted for i in p})
        chosen = [rows[i] for i in unique]
        output.extend(chosen)
        stats[fn.__name__] = dict(
            candidates=len(rows),
            edges_before=len(pairs),
            excluded_edges=len(pairs) - len(accepted),
            selected=len(unique),
            over128=sum(sizes[i] > 128 for i in unique),
            families=len({r["family"] for r in chosen}),
            actions=Counter(r["tasks"][0]["action"] for r in chosen),
            pairs=accepted,
        )
    FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output))
    save(
        EV / "r32-controls/public.json",
        dict(code=sha(__file__), sha=sha(FILE), stats=stats),
    )
    print({k: {a: b for a, b in v.items() if a != "pairs"} for k, v in stats.items()})


if __name__ == "__main__":
    main()
