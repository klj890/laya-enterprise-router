"""Descriptive counts only for previously seen v1/v2 diagnostic splits. No inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FILES=("data/test.jsonl","data/challenge.jsonl","data-v2/test.jsonl")


def inventory():
    result={}
    for name in FILES:
        raw=(ROOT/name).read_bytes()
        rows=[json.loads(line) for line in raw.splitlines()]
        texts=[" ".join(m["content"] for m in r["state"] if m["role"]=="user") for r in rows]
        terms=[re.findall(r"[A-Za-z]{2,}",s) for s in texts]
        result[name]=dict(sha256=sha256(raw).hexdigest(),n=len(rows),
                          labels=Counter(r["label"] for r in rows),
                          clarify_reasons=Counter(r.get("reason_type","unspecified") for r in rows
                                                  if r["label"]=="clarify"),
                          latin_rows=sum(bool(parts) for parts in terms),
                          latin_inventory=Counter(word for parts in terms for word in parts))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    with p.parse_args().output.open("x") as stream:
        json.dump(inventory(),stream,ensure_ascii=False,indent=2)
        stream.write("\n")
