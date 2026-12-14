"""Offline archive integrity and optional reconstruction of ignored inputs."""

import gzip
import json
import sys

from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r47-r52-manifest.json"


def restore():
    out = ROOT / "checkpoints/r47/work"
    out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((EV / "r52/lock.json").read_text())["inputs"]
    hashes = []
    for name, expected in inputs.items():
        target = out / name
        if not target.exists():
            if name in ("train.json", "confirm.json", "timed.json"):
                payload = gzip.decompress((EV / "r52" / (name + ".gz")).read_bytes())
            else:
                src = {
                    "assets.json": EV / "r48/assets.json",
                    "schema.json": ROOT / "checkpoints/run-3/schema.json",
                    "long_task.py": ROOT / "src/enterprise_router/long_task.py",
                }.get(name, ROOT / "scripts" / name)
                payload = src.read_bytes()
            with target.open("xb") as f:
                f.write(payload)
        if digest(target) != expected:
            raise ValueError(name)
        hashes.append(expected + "  " + name + "\n")
    checksum = out / "code.sha256"
    if not checksum.exists():
        with checksum.open("x") as f:
            f.writelines(hashes)
    if checksum.read_text() != "".join(hashes):
        raise ValueError(checksum)
    from r52_evaluate import verify

    verify()
    print("frozen inputs verified")


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for pattern in (
            "docs/plans/r47-r52-*.md",
            "reports/*r47-r52*.*",
            "reports/r52-*.md",
            "reports/evidence/r4[78]/**/*",
            "reports/evidence/r52/**/*",
            "scripts/r4[789]_*.py",
            "scripts/r52_*.py",
            "scripts/r52_run.sh",
            "scripts/verify_dual_laya.py",
            "tests/test_laya_dual_research.py",
        ):
            files.update(
                p
                for p in ROOT.glob(pattern)
                if p.is_file() and not p.name.startswith(".")
            )
        with MANIFEST.open("x") as f:
            json.dump(
                {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
                f,
                indent=2,
            )
            f.write("\n")
    check(MANIFEST)
    if sys.argv[1:] == ["--restore"]:
        restore()


if __name__ == "__main__":
    main()
