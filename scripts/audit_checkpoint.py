"""Verify saved weights, including frozen-module equality after float32 conversion."""
import hashlib
import json
import argparse
from pathlib import Path

from safetensors import safe_open
import torch

torch.set_num_threads(2)
parser = argparse.ArgumentParser()
parser.add_argument("--base", default="checkpoints/base")
parser.add_argument("--trained", default="checkpoints/run-2")
parser.add_argument("--output", default="reports/checkpoint-audit.json")
args = parser.parse_args()
base = Path(args.base) / "model.safetensors"
trained = Path(args.trained) / "model.safetensors"
audit = {"frozen_tensors": 0, "frozen_changed": [], "trained_tensors": 0,
         "trained_changed": 0, "total_parameters": 0}
with safe_open(base, framework="pt", device="cpu") as before, safe_open(trained, framework="pt", device="cpu") as after:
    assert set(before.keys()) == set(after.keys())
    for key in before.keys():
        old, new = before.get_tensor(key).float(), after.get_tensor(key)
        assert old.shape == new.shape
        audit["total_parameters"] += new.numel()
        equal = torch.equal(old, new)
        if key.startswith(("encoder.", "act_head.")):
            audit["frozen_tensors"] += 1
            if not equal:
                audit["frozen_changed"].append(key)
        else:
            audit["trained_tensors"] += 1
            audit["trained_changed"] += int(not equal)
assert not audit["frozen_changed"]
assert audit["trained_changed"] > 0
audit["sha256"] = {}
for path in (base, trained):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    audit["sha256"][str(path)] = digest.hexdigest()
Path(args.output).write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit))
