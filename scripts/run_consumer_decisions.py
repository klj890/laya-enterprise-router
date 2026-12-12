"""Label-free R24 inference. One fresh process per model, no hosted endpoint."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

LABELS = ("retrieve","skip","clarify")
INPUTS = "a6c0f574be01133a2e2d82eb2430a825b1c8b7cceb32dffb19b1bc2bdde9f0bb"
SCHEMA = "7dcf45a71655f0e2a6b336cf88d701aab79bb7b51090cf05333f27a37950e4ea"
WEIGHTS = {"laya":"bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9",
           "kev":"9b908623acb162118575f4e7a94524f9c139c335be4bfb74d6cfceca01e1885a",
           "flash":"acfe5d1b0b3d37ca4fe1a6855418908fc55f8c4ab192fcea702799a5493d44a6"}
CLOCK = time.perf_counter


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def probabilities(values):
    require(set(values)==set(LABELS),"Invalid option names")
    p = [values[k] for k in LABELS]
    require(all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1 for x in p)
            and abs(sum(p)-1)<=0.0005,"Invalid option probabilities")
    return [x/sum(p) for x in p]


def preflight(args):
    require(sha(args.inputs)==INPUTS and sha(args.schema)==SCHEMA,"Input or schema drift")
    data = json.loads(args.inputs.read_text())
    questions = json.loads(args.schema.read_text())
    require(tuple(questions["rag_action"]["criteria"])==LABELS,"Option order")
    require(len(data)==1518 and all(set(d)=={"index","state"} and d["index"]==i
            and isinstance(d["state"],str) for i,d in enumerate(data)),"Unexpected payload")
    root = args.weights
    p = {"laya":root/"model.safetensors","kev":root/"adapter_model.safetensors","flash":root}[args.model]
    require(sha(p)==WEIGHTS[args.model],"Model hash mismatch")
    if args.model=="laya":
        require(sha(root/"schema.json")==SCHEMA,"Wrong Laya schema")
    if args.model=="kev":
        require(sha(root/"head.pt")=="f400bd12802b2b105ae45d6b03774a158a3db4fccff42413734ddca2e5c920b6",
                "Head hash mismatch")
        require(sha(args.base/"model.safetensors-00001-of-00001.safetensors")==
                "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c","Base drift")
    return data,questions


def load_torch(args,schema,record):
    start = CLOCK()
    import torch
    torch.set_num_threads(2)
    device = args.device
    if device=="cuda":
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,"Expected one GPU")
        record["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    elif device=="mps":
        require(torch.backends.mps.is_available(),"MPS unavailable")
    record["torch"] = torch.__version__
    if args.model=="laya":
        from enterprise_router.runtime import encode_rows, load_agent, probabilities as softmax, raw_logits
        from laya.common import serialize_state
        record.update(laya=version("laya"),precision="float32")
        cfg = json.loads((args.weights/"rl_agent_config.json").read_text())
        require(cfg["max_len"]==256 and cfg["head_max_len"]==128 and len(set(cfg["temperature"]))==1,
                "Budget/temperature drift")
        t = CLOCK()
        agent = load_agent(args.weights,device)
        record["temperature"] = cfg["temperature"][0]
        require(next(agent.model.parameters()).dtype==torch.float32,"Precision drift")

        def predict(text):
            # The legacy encoder expects a label to collate. A constant placeholder
            # is never sent to the model or used as a reference for evaluation.
            state = json.loads(text)
            require(serialize_state(state)==text,"Serialization drift")
            items = encode_rows(agent,schema,[dict(state=state,label=LABELS[0])],256,128)
            logits,_ = raw_logits(agent,items,batch_size=1)
            probs = softmax(logits,record["temperature"])[0].tolist()
            return dict(zip(LABELS,probs,strict=True)),len(items[0]["ids"]),bool(items[0]["state_truncated"])
    else:
        from kev.checkpoint import Checkpoint, LoadOptions
        from kev.api import SystemOneRequest, to_record, prepare_request
        from kev.model import admit
        require(device=="cuda","Use the approved single CUDA path")
        t = CLOCK()
        ck = Checkpoint(str(args.weights.resolve()))
        require(ck.meta.base=="Qwen/Qwen3.5-0.8B-Base" and
                ck.meta.base_revision.startswith("dc7cdfe2"),"Unexpected adapter base")
        tok,m = ck.load("cuda",LoadOptions(dtype=torch.bfloat16,merge=True,backend="torch",
                                           fused=False,cuda_graphs=False))
        record.update(precision=str(next(m.lm.parameters()).dtype),temperature=ck.meta.temperature,
                      base=ck.meta.base,base_revision=ck.meta.base_revision)
        require(next(m.lm.parameters()).device.type=="cuda","Wrong execution device")

        @torch.inference_mode()
        def predict(text):
            req = SystemOneRequest(state=text,questions=schema)
            rec,meta = to_record(prepare_request(req))
            enc = admit(m,tok,rec,truncate=False)
            p = m.probs(enc)[0].float().cpu().tolist()
            return dict(zip(meta[0]["keys"],p,strict=True)),len(enc["ids"]),False
    if device=="cuda":
        torch.cuda.synchronize()
    elif device=="mps":
        torch.mps.synchronize()
    record.update(import_seconds=t-start,load_seconds=CLOCK()-t)
    return predict


def load_flash(args,schema,record,children):
    require(args.device=="cuda" and args.server,"Expected local CUDA server")
    endpoint = "http://127.0.0.1:"+str(args.port)
    http = build_opener(ProxyHandler({}))
    def get(path,body=None):
        req = Request(endpoint+path,data=None if body is None else json.dumps(body,ensure_ascii=False).encode(),
                      headers={"Content-Type":"application/json"})
        with http.open(req,timeout=30) as response:
            return json.load(response)
    cmd = [str(args.server.resolve()),"-m",str(args.weights.resolve()),"--host","127.0.0.1",
           "--port",str(args.port),"-c","4096","-ub","4096","-b","4096","-ngl","99","-np","1",
           "--cache-ram","0","--no-warmup"]
    record.update(server_sha256=sha(args.server),precision="IQ4_XS",command=cmd,import_seconds=0)
    start = CLOCK()
    log = args.out/"server.log"
    with log.open("xb") as stream:
        child = subprocess.Popen(cmd,stdout=stream,stderr=stream)
    children.append(child)
    while True:
        require(child.poll() is None and CLOCK()-start<180,"Server did not start")
        try:
            if get("/health").get("status")=="ok":
                break
        except OSError:
            pass
        time.sleep(.2)
    require("CUDA0" in log.read_text(errors="replace") and child.poll() is None,"CUDA offload unverified")
    record.update(load_seconds=CLOCK()-start)
    def predict(text):
        reply = get("/v1/systemone",dict(state=text,questions=schema,cache_prompt=False))
        result = reply["answers"]["rag_action"]
        return result["probabilities"],reply.get("usage",{}).get("input_tokens"),bool(reply.get("truncated",False))
    return predict


def memory(device):
    m = dict(rss_max_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
             (1 if sys.platform=="darwin" else 1024))
    if device=="mps":
        import torch
        m.update(mps_driver=torch.mps.driver_allocated_memory(),mps_allocated=torch.mps.current_allocated_memory())
    if device=="cuda" and "torch" in sys.modules:
        import torch
        m.update(cuda_peak_allocated=torch.cuda.max_memory_allocated(),cuda_peak_reserved=torch.cuda.max_memory_reserved())
    return m


def infer(fn,row):
    start = CLOCK()
    try:
        values,tokens,truncated = fn(row["state"])
        p = probabilities(values)
        result = dict(p=p,choice=LABELS[p.index(max(p))],tokens=tokens,truncated=truncated)
    except Exception as exc:
        result = dict(error=type(exc).__name__+": "+str(exc)[:350])
    return dict(index=row["index"],seconds=CLOCK()-start,**result)


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    data,schema = preflight(args)
    args.out.mkdir(parents=True,exist_ok=False)
    record = dict(model=args.model,device=args.device,code=sha(__file__),inputs=INPUTS,schema=SCHEMA,
                  weights=WEIGHTS[args.model],python=platform.python_version(),platform=platform.platform(),
                  start=datetime.now(timezone.utc).isoformat(),status="running",warmup=[],completed=0)
    start = CLOCK()
    children = []
    monitor = None
    try:
        if args.device=="cuda":
            with (args.out/"gpu.csv").open("xb") as gpu:
                monitor = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                                            "--format=csv,noheader,nounits","-lms","100"],stdout=gpu)
        predict = (load_flash(args,schema,record,children) if args.model=="flash"
                   else load_torch(args,schema,record))
        peak = memory(args.device)
        def sample():
            for k,v in memory(args.device).items():
                peak[k] = max(peak.get(k,0),v)
            if monitor:
                require(monitor.poll() is None,"GPU sampling stopped")
                with (args.out/"gpu.csv").open("rb") as f:
                    f.seek(max(0,f.seek(0,2)-600))
                    lines = f.read().decode().splitlines()[1:-1]
                if len(lines)>=3:
                    require(min(int(l.split(",")[1]) for l in lines[-3:])<=12288,"12 GiB limit")
        for row in data[:5]:
            result = infer(predict,row)
            record["warmup"].append(result)
            require("error" not in result,"Warmup failed: "+result.get("error",""))
            sample()
        record["sampled_peak"] = peak
        with (args.out/"predictions.jsonl").open("x") as f:
            for row in data:
                result = infer(predict,row)
                f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
                record["completed"]+=1
                sample()
                if "out of memory" in result.get("error","").lower():
                    raise RuntimeError("Out of memory")
                if children:
                    require(children[0].poll() is None,"Local engine exited")
                if record["completed"]%100==0:
                    print(record["completed"],round(CLOCK()-start,2),flush=True)
        record.update(status="ok",predictions=sha(args.out/"predictions.jsonl"))
    except BaseException as exc:
        record.update(status="failed",error=repr(exc)[:600])
        raise
    finally:
        for proc in [*children,monitor]:
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        record.update(wall_seconds=CLOCK()-start,finish=datetime.now(timezone.utc).isoformat())
        (args.out/"run.json").write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--schema",type=Path,default=Path("schema.json"))
    parser.add_argument("--model",choices=("laya","kev","flash"),required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    parser.add_argument("--base",type=Path)
    parser.add_argument("--server",type=Path)
    parser.add_argument("--port",type=int,default=18873)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
