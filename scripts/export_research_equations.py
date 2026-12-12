"""Append numbered formulas from registered plans, leaving the original verified F01–F33 intact."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PLANS = [
    ("clarification-contrasts", ("F34", "F35", "F36")),
    ("clarification-ranking", ("F37",)),
    ("template-attribution", ("F38", "F39", "F40", "F41")),
    ("class-balance", ("F42", "F43")),
    ("clause-evidence", ("F44", "F45", "F46")),
    ("clarification-ceiling", ("F47", "F48")),
    ("three-way-reopening", ("F49", "F50")),
    ("visible-information", ("F51", "F52")),
    ("historical-budget", ("F53", "F54")),
    ("record-alignment", ("F55", "F56", "F57")),
    ("record-counterfactual", ("F58", "F59")),
    ("independent-records", ("F60", "F61", "F62")),
    ("context-residual", ("F63", "F64", "F65")),
    ("sibling-relevance", ("F66", "F67")),
    ("context-sources", ("F68", "F69")),
    ("consumer-decisions", ("F70", "F71", "F72")),
]
EDITIONS = {13: 2, 14: 3, 15: 4, 16: 6, 17: 8, 18: 9, 19: 11, 20: 12, 21: 13, 22: 14, 23: 15, 24: 16}


def render(through=24):
    if through not in EDITIONS:
        raise ValueError("Unknown formula edition")
    tex = (ROOT / "reports/mathematical-methods.tex").read_text().rstrip()
    for name, tags in PLANS[:EDITIONS[through]]:
        source = ROOT / "docs/plans" / f"2026-12-12-{name}.md"
        blocks = re.findall(r"^\$\$\n(.*?)\n\$\$$", source.read_text(), re.M | re.S)
        for tag, block in zip(tags, blocks, strict=True):
            if re.findall(r"\\tag\{(.*?)\}", block) != [tag] or "\\label{laya:"+tag+"}" in tex:
                raise ValueError("Equation tag drift")
            tex += ("\n\n% " + source.name + "\n\\begin{equation}\n" + block +
                    "\n\\label{laya:" + tag + "}\n\\end{equation}")
    return tex + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=tuple(EDITIONS), default=13)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rendered = render(args.through)
    with args.output.open("x") as output:
        output.write(rendered)
