"""Remove only the experiment scratch after validation and remote hash checks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    scratch = args.scratch.resolve(strict=True)
    evidence = args.evidence.resolve(strict=True)
    if scratch.parent != Path("/private/tmp") or not scratch.name.startswith("laya-e3-rebuild."):
        parser.error("Expected the dedicated rebuild scratch under /private/tmp")
    for filename in ("short-validation-comparison.json", "long-validation-comparison.json",
                     "frozen-control-comparison.json", "frozen-control-training-metadata.json"):
        with (evidence / filename).open() as stream:
            json.load(stream)
    expected = {name: digest for digest, name in
                (line.split() for line in (evidence / "checkpoints.sha256").read_text().splitlines())}
    for short_name in ("e1", "e3"):
        digest, remote = (evidence / f"{short_name}-remote-sha256.txt").read_text().split()
        candidate = Path(remote).name
        relative = f"{candidate}/model.safetensors"
        if not candidate.startswith(short_name + "-") or digest != expected.get(relative):
            raise ValueError(f"Remote evidence differs for {short_name}")
        with (scratch / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Temporary checkpoint differs for {short_name}")
    proof = evidence / "local-scratch-cleanup.json"
    if proof.exists():
        parser.error("Cleanup proof already exists")
    files = [path.stat() for path in scratch.rglob("*") if path.is_file()]
    total = sum(item.st_size for item in files)
    linked_elsewhere = sum(item.st_size for item in files if item.st_nlink > 1)
    shutil.rmtree(scratch)
    with proof.open("x", encoding="utf-8") as stream:
        json.dump({"removed_apparent_bytes": total, "bytes_with_remaining_links_at_cleanup": linked_elsewhere,
                   "finished_utc": datetime.now(timezone.utc).isoformat(),
                   "remote_sha256_confirmed": ["e1", "e3"]}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
