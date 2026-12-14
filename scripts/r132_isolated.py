"""Recalculate 4 derived output files from isolated copies, no model or service."""

from pathlib import Path
import os
import sys
import shutil
import subprocess
import tempfile
from r123_panel import D, ROOT, write, files


def replay():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "scripts").mkdir()
        for path in (ROOT / "scripts").glob("*.py"):
            shutil.copyfile(path, root / "scripts" / path.name)
        dest = root / "reports/evidence/r132"
        dest.mkdir(parents=True)
        names = ["paired.json", "latency.json", "replay.json"]
        for p in D.glob("*"):
            if p.is_file() and p.name not in names + ["independent.json"]:
                shutil.copyfile(p, dest / p.name)
        for name in ["r130_score", "r132_replay", "r132_tables"]:
            subprocess.run(
                [sys.executable, "scripts/" + name + ".py"],
                env={**os.environ, "PYTHONPATH": f"{root}/src:{root}/scripts"},
                cwd=root,
                check=True,
            )
        paths = [D / n for n in names] + [ROOT / "reports/r132-tables.md"]
        assert all(
            (root / p.relative_to(ROOT)).read_bytes() == p.read_bytes() for p in paths
        )
        if sys.argv[1:] == ["--record"]:
            write(
                D / "independent.json",
                dict(
                    mode="isolated, no checkpoints or stored target outputs, byte-for-byte recomputation",
                    outputs=files(paths),
                ),
            )
        print(len(paths), "reproduced")


if __name__ == "__main__":
    replay()
