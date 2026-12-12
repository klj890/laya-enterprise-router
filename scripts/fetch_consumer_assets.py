"""Run in a fresh R24 workspace with the fixed public asset manifest."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time


def fetch(item):
    path = Path(item["path"])
    if path.is_absolute() or ".." in path.parts or not item["url"].startswith(
            ("https://huggingface.co/", "https://github.com/ggml-org/llama.cpp/")):
        raise ValueError(path)
    path.parent.mkdir(exist_ok=True)
    part = path.with_name(path.name + ".part")
    start = time.monotonic()
    if not path.exists() and (not part.exists() or part.stat().st_size < item["size"]):
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600",
                        "--proto", "=https", "-C", "-", "-o", str(part), item["url"]], check=True)
    src = path if path.exists() else part
    size = src.stat().st_size
    with src.open("rb") as f:
        digest = (hashlib.file_digest(f, "sha256") if len(item["sha"]) == 64 else
                  hashlib.sha1(f"blob {size}\0".encode() + f.read()))
    if size != item["size"] or digest.hexdigest() != item["sha"]:
        raise ValueError(f"Integrity check failed for {path} ({size} bytes)")
    if src == part:
        part.rename(path)
    print(path, size, digest.hexdigest(), round(time.monotonic()-start, 3), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, json.loads(Path("files.json").read_text())))
