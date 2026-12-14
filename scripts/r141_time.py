"""Local serial measurements with no feature cache or partition labels."""

import gc
import random
from time import perf_counter
import numpy as np
from r138_eval import (
    init,
    Reader,
    heads,
    old_model,
    old_predict,
    run3,
    single,
    load_questions,
    load_deployment_policy,
    BASE,
)
from r133_input import D, MAIN, verify, read, write, sha, evaluation
from enterprise_router.long_task import plan_request
import torch


def measure(reader, key, model, s):
    start = perf_counter()
    plan = plan_request(s[-1]["content"], reader.tok)
    assert plan["path"] == "short"
    if key == MAIN:
        z = single(reader, model, [s])
    elif key == "R132":
        z = old_predict(reader, model, [s])
    else:
        z, _ = run3(reader, *model, [s])
    y = int(z.argmax(1)[0])
    torch.mps.synchronize()
    return (perf_counter() - start) * 1000, y


def main():
    verify()
    init()
    states = [a["state"] for a in evaluation()[:184]]
    with np.load(D / "scores.npz") as z:
        pred = {k: z[k][:184].argmax(1) for k in ["run3", "R132", MAIN]}
    assert sha(D / "scores.npz") == read(D / "infer.json")["sha"]
    events = []
    arms = list(pred)
    for rep in range(3):
        order = list(range(len(states)))
        random.Random(1410 + rep).shuffle(order)
        for k in arms[rep:] + arms[:rep]:
            gc.collect()
            torch.mps.empty_cache()
            t = perf_counter()
            reader = Reader("B", "mps")
            if k == MAIN:
                model = heads()[0][MAIN]
            elif k == "R132":
                model = old_model()
            else:
                model = (
                    load_questions(BASE / "schema.json"),
                    load_deployment_policy(BASE / "policy.json"),
                )
            torch.mps.synchronize()
            load = perf_counter() - t
            first = measure(reader, k, model, states[0])[0]
            for i in order[:6]:
                measure(reader, k, model, states[i])
            rows = []
            for i in order:
                ms, y = measure(reader, k, model, states[i])
                rows.append(dict(i=i, ms=ms, y=y, diff=bool(y != pred[k][i])))
            events.append(dict(key=k, rep=rep, load_s=load, first_ms=first, rows=rows))
            print(
                rep,
                k,
                round(load, 3),
                round(first, 2),
                sum(a["diff"] for a in rows),
                flush=True,
            )
            del reader, model
    write(D / "trials.json", events)


if __name__ == "__main__":
    main()
