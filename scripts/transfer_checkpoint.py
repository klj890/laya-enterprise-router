"""Move an exact SafeTensors checkpoint using byte ranges changed from run-3."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile


CHUNK = 1024 * 1024
WEIGHTS = "model.safetensors"
SIDECARS = ("schema.json", "policy.json", "rl_agent_config.json",
            "training_metadata.json", "training_log.jsonl")
STATIC_DIRS = ("encoder", "tokenizer")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_header(stream):
    prefix = stream.read(8)
    size = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < size < 1024 * 1024:
        raise ValueError("Invalid SafeTensors header")
    header = stream.read(size)
    layout = json.loads(header)
    layout.pop("__metadata__", None)
    return prefix + header, layout


def equal_range(left, right, old_offset, new_offset, size):
    left.seek(old_offset)
    right.seek(new_offset)
    for offset in range(0, size, CHUNK):
        count = min(CHUNK, size - offset)
        if left.read(count) != right.read(count):
            return False
    return True


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def static_hashes(checkpoint):
    return {path.relative_to(checkpoint).as_posix(): sha256(path)
            for directory in STATIC_DIRS for path in (checkpoint / directory).rglob("*")
            if path.is_file()}


def pack(source, target):
    static = static_hashes(target)
    if not static or static != static_hashes(source):
        raise ValueError("Expected identical encoder and tokenizer sidecars")
    manifest = {"source_sha256": sha256(source / WEIGHTS), "target_sha256": sha256(target / WEIGHTS),
                "ranges": [], "sidecars": {name: sha256(target / name) for name in SIDECARS},
                "static_hashes": static}
    with (source / WEIGHTS).open("rb") as left, (target / WEIGHTS).open("rb") as right, \
            tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        source_header, source_layout = read_header(left)
        target_header, target_layout = read_header(right)
        add_bytes(archive, "header.bin", target_header)
        for index, (name, tensor) in enumerate(sorted(target_layout.items(), key=lambda pair: pair[1]["data_offsets"])):
            first, last = tensor["data_offsets"]
            size = last - first
            prior = source_layout.get(name)
            if prior and prior["data_offsets"][1] - prior["data_offsets"][0] == size:
                offset = len(source_header) + prior["data_offsets"][0]
                if equal_range(left, right, offset, len(target_header) + first, size):
                    manifest["ranges"].append({"size": size, "source_offset": offset})
                    continue
            member = f"tensor-{index}.bin"
            info = tarfile.TarInfo(member)
            info.size = size
            right.seek(len(target_header) + first)
            archive.addfile(info, right)
            manifest["ranges"].append({"size": size, "member": member})
        for name in SIDECARS:
            archive.add(target / name, arcname=name)
        add_bytes(archive, "manifest.json", json.dumps(manifest).encode())


def restore(source, capsule, target):
    manifest = json.loads((capsule / "manifest.json").read_text())
    if (sha256(source / WEIGHTS) != manifest["source_sha256"] or target.exists()
            or static_hashes(source) != manifest["static_hashes"]):
        raise ValueError("Source identity differs or target already exists")
    pending = target.with_name(target.name + ".pending")
    pending.mkdir()
    with (source / WEIGHTS).open("rb") as left, (pending / WEIGHTS).open("wb") as output:
        output.write((capsule / "header.bin").read_bytes())
        for item in manifest["ranges"]:
            size = item["size"]
            if "source_offset" in item:
                left.seek(item["source_offset"])
                for offset in range(0, size, CHUNK):
                    count = min(CHUNK, size - offset)
                    chunk = left.read(count)
                    if len(chunk) != count:
                        raise ValueError("Source tensor range was truncated")
                    output.write(chunk)
            else:
                path = capsule / item["member"]
                if path.stat().st_size != size:
                    raise ValueError("Delta tensor size differs")
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, output, CHUNK)
    if sha256(pending / WEIGHTS) != manifest["target_sha256"]:
        raise ValueError("Restored checkpoint digest differs")
    for name in SIDECARS:
        if sha256(capsule / name) != manifest["sidecars"][name]:
            raise ValueError(f"Sidecar digest differs: {name}")
        shutil.copy2(capsule / name, pending / name)
    for directory in STATIC_DIRS:
        shutil.copytree(source / directory, pending / directory)
    pending.rename(target)
    print(manifest["target_sha256"], target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("pack", "restore"):
        command = subcommands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("target", type=Path)
        if name == "restore":
            command.add_argument("capsule", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source, args.target)
    else:
        restore(args.source, args.capsule, args.target)


if __name__ == "__main__":
    main()
