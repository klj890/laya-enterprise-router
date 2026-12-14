"""Anonymous public, pinned, data-only downloads; no repository code is executed."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


def get(path):
    for r in json.loads(Path(path).read_text()):
        p = Path(r["path"])
        p.parent.mkdir(exist_ok=True)
        if not p.is_file():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "400",
                    r["url"],
                    "-o",
                    str(p),
                ],
                check=True,
            )
        assert p.stat().st_size == r["size"], p
        if r.get("sha256"):
            with p.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"], p
        else:
            assert (
                hashlib.sha1(
                    ("blob " + str(p.stat().st_size) + "\0").encode() + p.read_bytes()
                ).hexdigest()
                == r["blob"]
            ), p
        print("verified", p, flush=True)


def manifest():
    out = []
    d = Path("checkpoints/r47/models")
    for meta, local, files in [
        (
            "v-full",
            "vega",
            "config.json engine.safetensors port.safetensors stats.npz vega_config.json",
        ),
        (
            "qwen-meta",
            "Qwen3.5-0.8B",
            "config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors.index.json model.safetensors-00001-of-00001.safetensors preprocessor_config.json video_preprocessor_config.json",
        ),
    ]:
        data = json.loads((d / (meta + ".json")).read_text())
        for r in data["siblings"]:
            f = r["rfilename"]
            if f in files.split():
                out.append(
                    dict(
                        path=local + "/" + f,
                        size=r["size"],
                        sha256=r.get("lfs", {}).get("sha256"),
                        blob=r["blobId"],
                        url="https://huggingface.co/"
                        + data["id"]
                        + "/resolve/"
                        + data["sha"]
                        + "/"
                        + f,
                    )
                )
    assert len(out) == 13
    Path("reports/evidence/r48/assets.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        manifest()
    else:
        get(sys.argv[1])
