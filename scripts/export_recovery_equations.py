"""Append R30 formulas without changing the archived R29 source."""
import argparse
from pathlib import Path
import re

from semantic_recovery import PLAN
from export_language_equations import render as previous
from run_consumer_decisions import require


def render():
    text=previous().rstrip()
    for path,tags in ((PLAN,("F94","F95","F96","F97")),(PLAN.with_name(PLAN.stem+"-followup.md"),("F98",))):
        blocks=re.findall(r"^\$\$\n(.*?)\n\$\$$",path.read_text(),re.M|re.S)
        for tag,block in zip(tags,blocks,strict=True):
            require(re.findall(r"\\tag\{(.*?)\}",block)==[tag],"Equation drift")
            text+="\n\n% "+path.name+"\n\\begin{equation}\n"+block+"\n\\label{laya:"+tag+"}\n\\end{equation}"
    require(len(set(re.findall(r"\\label\{laya:(.*?)\}",text)))==102,"Unexpected formula count")
    return text+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=render()
    with args.output.open("x") as out:
        out.write(result)
