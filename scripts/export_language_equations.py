"""Append R29 formulas without changing the archived R28 source."""
import argparse
from pathlib import Path
import re

from weight_language import PLAN
from export_factor_equations import render as previous
from run_consumer_decisions import require


def render():
    text=previous().rstrip()
    for path,tags in ((PLAN,("F91","F92","F93")),):
        blocks=re.findall(r"^\$\$\n(.*?)\n\$\$$",path.read_text(),re.M|re.S)
        for tag,block in zip(tags,blocks,strict=True):
            require(re.findall(r"\\tag\{(.*?)\}",block)==[tag],"Equation drift")
            text+="\n\n% "+path.name+"\n\\begin{equation}\n"+block+"\n\\label{laya:"+tag+"}\n\\end{equation}"
    require(len(set(re.findall(r"\\label\{laya:(.*?)\}",text)))==97,"Unexpected formula count")
    return text+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=render()
    with args.output.open("x") as out:
        out.write(result)
