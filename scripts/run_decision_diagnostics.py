"""Label-free R25 GPU run from the existing R24 working directory."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request

from run_consumer_decisions import load_flash, require, sha, WEIGHTS

REQUESTS = "d4c91c4a3b6544672501e07845f9d1192524f887e29ad958974c39d6aa22697c"
ENGINE = "c160d7cd2210aecb1410728e1c85ec25e6ae566634fd6c394b6c8d6b96fda6f3"
RUNNER = "c1bdebcab13d4312d15865e3cef7c49a95dc25e825206afbe8cd1a801a320d84"


def validate(p, keys):
    require(set(p)==set(keys) and all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1
                                     for x in p.values()) and abs(sum(p.values())-1)<=.0005,"Probability drift")
    return max(keys,key=p.get)


def run(inputs, out):
    args = argparse.Namespace(device="cuda",port=18873,server=Path("engine/bin/llama-server"),
                              weights=Path("flash/d3-flash-Artemis-IQ4_XS.gguf"),out=out)
    require(sha(inputs)==REQUESTS and sha(args.server)==ENGINE and sha(args.weights)==WEIGHTS["flash"]
            and sha("run_consumer_decisions.py")==RUNNER,"File drift")
    requests = json.loads(inputs.read_text())
    require(len(requests)==4499 and all(set(r)=={"questions","state"} for r in requests),"Unexpected payload")
    out.mkdir(exist_ok=False)
    os.environ["LLAMA_ARG_LOG_VERBOSITY"]="4"
    http = build_opener(ProxyHandler({}))
    def infer(idx):
        body = requests[idx]
        key, = body["questions"]
        opts = list(body["questions"][key]["criteria"])
        start = time.perf_counter()
        req = Request("http://127.0.0.1:18873/v1/systemone",
                      data=json.dumps(dict(body,cache_prompt=False),ensure_ascii=False).encode(),
                      headers={"Content-Type":"application/json"})
        with http.open(req,timeout=25) as res:
            reply = json.load(res)
        probs = reply["answers"][key]["probabilities"]
        require(not reply.get("truncated",False),"Unexpected truncation")
        return dict(index=idx,p=probs,choice=validate(probs,opts),tokens=reply["usage"]["input_tokens"],
                    truncated=False,seconds=time.perf_counter()-start)

    kids = []
    rec = dict(start=datetime.now(timezone.utc).isoformat(),requests=REQUESTS,engine=ENGINE,
               weights=WEIGHTS["flash"],runner=sha(__file__),completed=0,status="running",warmup=[])
    t = time.perf_counter()
    try:
        with (out/"gpu.csv").open("xb") as f:
            monitor = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                                        "--format=csv,noheader,nounits","-lms","100"],stdout=f)
        kids.append(monitor)
        load_flash(args,requests[0]["questions"],rec,kids)
        for i in range(5):
            rec["warmup"].append(infer(i))
        with (out/"predictions.jsonl").open("x") as f:
            for idx in range(len(requests)):
                require(all(p.poll() is None for p in kids) and time.perf_counter()-t<1150,"Process/time guard")
                if idx%10==0:
                    with (out/"gpu.csv").open("rb") as gpu:
                        gpu.seek(max(0,gpu.seek(0,2)-500))
                        lines = gpu.read().decode().splitlines()[1:-1]
                        require(len(lines)>=3 and max(int(l.split(",")[1]) for l in lines[-3:])<=12288,
                                "GPU sampling or 12 GiB guard")
                result=infer(idx)
                f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
                rec["completed"]+=1
                if rec["completed"]%250==0:
                    print(rec["completed"],round(time.perf_counter()-t,2),flush=True)
        rec.update(status="ok",predictions=sha(out/"predictions.jsonl"))
    except BaseException as exc:
        rec.update(status="failed",error=repr(exc)[:300])
        raise
    finally:
        for p in reversed(kids):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        rec.update(finish=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-t)
        (out/"run.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.inputs,args.out)
