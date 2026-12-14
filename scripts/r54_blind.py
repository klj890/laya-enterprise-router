"""Blind review of the primary contrast. No prediction access."""

import json
import random
import sys
from r54_panel import D, K, SOURCES, load_source, read, write, sha


def main():
    packet = []
    for s in SOURCES:
        rows, _ = load_source(s)
        packet.extend(
            r
            for r in rows
            if r["kind"] == "delete"
            or (r["kind"] == "system" and r["width"] == 8 and r["factor"] == "valid")
        )
    random.Random(5408).shuffle(packet)
    text = "".join(
        json.dumps([i, r["q"], r["h"]], ensure_ascii=False) + "\n"
        for i, r in enumerate(packet)
    )
    path = K / "blind.jsonl"
    if sys.argv[1] == "pack":
        path.write_text(text)
        print(len(packet), sha(path))
        return
    assert text == path.read_text()
    review = read(D / "second.json")
    assert set(review) == set(map(str, range(len(packet))))
    issues = []
    for i, r in enumerate(packet):
        b = review[str(i)]
        assert b in ("D", "R", "C", "T", "U")
        if b != ("D" if r["execution"] == "direct" else "R"):
            issues.append(
                dict(
                    index=i,
                    family=r["family"],
                    id=r["id"],
                    gold=r["execution"],
                    review=b,
                )
            )
    write(D / "blind.json", dict(n=len(packet), sha=sha(path), disagreements=issues))
    print(len(issues))


if __name__ == "__main__":
    main()
