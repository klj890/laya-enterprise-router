"""Append R27 formulas without changing the archived R26 source."""
import argparse
from pathlib import Path
import re

from run_context_applicability import PLAN
from export_object_equations import render as previous
from run_consumer_decisions import require


def render():
    text=previous().rstrip()
    post=PLAN.with_name(PLAN.stem+"-followup.md")
    erratum=PLAN.with_name(PLAN.stem+"-erratum.md")
    for path,tags in ((PLAN,("F82","F83","F84")),(post,("F85",)),(erratum,("F86",))):
        blocks=re.findall(r"^\$\$\n(.*?)\n\$\$$",path.read_text(),re.M|re.S)
        for tag,block in zip(tags,blocks,strict=True):
            require(re.findall(r"\\tag\{(.*?)\}",block)==[tag],"Equation drift")
            text+="\n\n% "+path.name+"\n\\begin{equation}\n"+block+"\n\\label{laya:"+tag+"}\n\\end{equation}"
    require(len(set(re.findall(r"\\label\{laya:(.*?)\}",text)))==90,"Unexpected formula count")
    return text+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=render()
    with args.output.open("x") as out:
        out.write(result)
