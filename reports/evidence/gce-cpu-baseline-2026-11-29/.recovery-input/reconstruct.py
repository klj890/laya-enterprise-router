"""Transport a checkpoint losslessly using the frozen public source weights."""
import array
import hashlib
import json
from pathlib import Path
import struct
import sys

EXPECTED = "bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9"
SOURCE = "9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204"
FROZEN = ("encoder.", "act_head.")


def read_header(stream):
    prefix = stream.read(8)
    length = int.from_bytes(prefix, "little")
    assert len(prefix) == 8 and 0 < length < 1_000_000
    raw = stream.read(length)
    return prefix + raw, json.loads(raw)


def expand(chunk, dtype):
    if dtype == "F32":
        return chunk
    if dtype == "BF16":
        expanded = bytearray(len(chunk) * 2)
        expanded[2::4] = chunk[0::2]
        expanded[3::4] = chunk[1::2]
        return expanded
    if dtype == "F16":
        values = array.array("f", (value for value, in struct.iter_unpack("<e", chunk)))
        if sys.byteorder != "little":
            values.byteswap()
        return values.tobytes()
    raise ValueError(f"Unsupported source dtype {dtype}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


assert expand(bytes.fromhex("803f40c0"), "BF16") == struct.pack("<ff", 1, -3)
assert expand(struct.pack("<ee", 1, -3), "F16") == struct.pack("<ff", 1, -3)
work = Path(".recovery-input")
target = Path("checkpoints/run-3/model.safetensors")
assert digest(work / "base.safetensors") == SOURCE
with (work / "base.safetensors").open("rb") as base, (work / "trained-tensors.bin").open("rb") as patch:
    base_prefix, base_header = read_header(base)
    checkpoint_prefix, header = read_header(patch)
    header.pop("__metadata__", None)
    pending = work / "reconstructed.safetensors.part"
    with pending.open("wb") as output:
        output.write(checkpoint_prefix)
        for name, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            first, last = info["data_offsets"]
            assert info["dtype"] == "F32" and output.tell() == len(checkpoint_prefix) + first, name
            if name.startswith(FROZEN):
                source = base_header[name]
                assert source["shape"] == info["shape"], name
                source_first, source_last = source["data_offsets"]
                remaining = source_last - source_first
                base.seek(len(base_prefix) + source_first)
                while remaining:
                    chunk = base.read(min(4 * 2**20, remaining))
                    assert chunk
                    output.write(expand(chunk, source["dtype"]))
                    remaining -= len(chunk)
            else:
                remaining = last - first
                while remaining:
                    chunk = patch.read(min(4 * 2**20, remaining))
                    assert chunk
                    output.write(chunk)
                    remaining -= len(chunk)
            assert output.tell() == len(checkpoint_prefix) + last, name
        assert not patch.read(1), "unexpected trailing patch bytes"
actual = digest(pending)
if actual != EXPECTED:
    raise RuntimeError(f"reconstructed SHA-256 mismatch: {actual}")
if not target.exists():
    pending.replace(target)
    print(f"Reconstructed and installed exact run-3 checkpoint (SHA-256 {actual})")
else:
    print(f"Reconstructed exact run-3 checkpoint (SHA-256 {actual}); transfer already complete")
