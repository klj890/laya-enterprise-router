"""R25 supplement. Preserve the exact R24 exporter covered by its evidence manifest."""
import argparse
from pathlib import Path
import re

from build_decision_diagnostics import PLAN
from export_research_equations import render as previous
from run_consumer_decisions import require


def render():
    tex = previous(24).rstrip()
    for path,tags in ((PLAN,("F73","F74","F75")),
                      (PLAN.with_name(PLAN.stem+"-control.md"),("F76",)),
                      (PLAN.with_name(PLAN.stem+"-followup.md"),("F77",))):
        blocks=re.findall(r"^\$\$\n(.*?)\n\$\$$",path.read_text(),re.M|re.S)
        for tag,block in zip(tags,blocks,strict=True):
            require(re.findall(r"\\tag\{(.*?)\}",block)==[tag],"Unexpected equation")
            tex+="\n\n% "+path.name+"\n\\begin{equation}\n"+block+"\n\\label{laya:"+tag+"}\n\\end{equation}"
    require(len(set(re.findall(r"\\label\{laya:(.*?)\}",tex)))==81,"Wrong count")
    return tex+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    path=parser.parse_args().output
    content=render()
    with path.open("x") as f:
        f.write(content)
