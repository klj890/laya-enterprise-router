"""Post-hoc, frozen mixed head only, no refit and no use for selection."""

from itertools import product
import re
import json
from collections import Counter
from r107_models import Router, init, embed
from r103_unified import ROOT, D, read, write, sha, load, msg, PRIMARY


def run():
    init()
    r = Router("mix")

    def predict(states):
        x = embed(r.agent, [dict(state=s) for s in states])
        y = x @ r.w + r.b
        return "".join("RSC"[j] for j in y.argmax(1))

    def summary(y, old):
        return dict(
            count=Counter(y),
            changed=sum(a != b for a, b in zip(y, old, strict=True)),
            y=y,
        )

    d = read(D / "mix.json")
    base = [
        (v["h"], v["q"], a)
        for v, a in zip(load(), d["pred"], strict=True)
        if v["kind"] in PRIMARY and v["h"]
    ]
    old = "".join(j[2] for j in base)
    new = {}
    for role in ("user", "assistant", "flat"):
        states = []
        for h, q, _ in base:
            s = msg(h, q)
            s[0]["role"] = role
            if role == "flat":
                s = msg("", h + "\n" + q)
            states.append(s)
        new[role] = summary(predict(states), old)
    pattern = re.compile(r"当前工作项涉及([^，]+)，已选定对象([A-Z]+)-([0-9]+)。")
    train = [
        json.loads(x) for x in (ROOT / "data-v3/train.jsonl").read_text().splitlines()
    ]
    control = Counter(
        (v["label"] + "-" + str("已选定" in v["state"][-1]["content"])) for v in train
    )
    data = [
        json.loads(x)
        for x in (ROOT / "data-v3/validation.jsonl").read_text().splitlines()
    ]
    old = "".join(
        a
        for a, v in zip(d["anchor_actions"], data, strict=True)
        if v["label"] != "clarify"
    )
    ablation = {}
    for topic, obj, code in product((0, 1), repeat=3):
        states = []
        for v in data:
            if v["label"] == "clarify":
                continue

            def sub(m):
                name, letters, num = m.groups()
                return (
                    ("本次处理的是" if topic else "当前工作项涉及")
                    + name
                    + ("，目标已经确定为" if obj else "，已选定对象")
                    + letters
                    + (" " if code else "-")
                    + num
                    + "。"
                )

            text, n = pattern.subn(sub, v["state"][-1]["content"])
            assert n == 1
            states.append([*v["state"][:-1], dict(v["state"][-1], content=text)])
        ablation[f"{topic}{obj}{code}"] = summary(predict(states), old)
    assert ablation["000"]["changed"] == 0
    write(
        D / "format.json",
        dict(
            plan=sha(ROOT / "docs/plans/r108-format.md"),
            lock=sha(D / "lock.json"),
            prefix=control,
            role=new,
            ablation=ablation,
        ),
    )


if __name__ == "__main__":
    run()
