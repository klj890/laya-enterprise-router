"""Same encoder, paired randomized ordering, no cross-request features."""

import gc
import random
from time import perf_counter
import torch
import numpy as np
from enterprise_router.long_task import plan_request
from r153_inputs import D, BASE, MAIN, fresh, verify, sha, read, write
from r159_eval import init, Reader, load
from r149_eval import forward


def measure(reader, w, state):
    t = perf_counter()
    assert plan_request(state[-1]["content"], reader.tok)["path"] == "short"
    y = int(forward(reader, w, [state]).argmax(1)[0])
    torch.mps.synchronize()
    return (perf_counter() - t) * 1000, y


def main():
    verify()
    init()
    states = [r["state"] for r in fresh()]
    sample = [i for i, r in enumerate(fresh()) if r["timed"]]
    assert len(sample) == 176
    assert sha(D / "scores.npz") == read(D / "infer.json")["sha"]
    arms = [BASE, MAIN]
    with np.load(D / "scores.npz") as scores:
        predictions = {k: scores[k][: len(states)].argmax(1) for k in arms}
    trials = []
    for rep in range(3):
        gc.collect()
        torch.mps.empty_cache()
        t = perf_counter()
        model = load()
        reader = Reader("B", "mps")
        torch.mps.synchronize()
        load_s = perf_counter() - t
        lead = arms[rep % 2]
        first = measure(reader, model[lead], states[0])[0]
        order = sample.copy()
        random.Random(1610 + rep).shuffle(order)
        for j in range(12):
            measure(reader, model[arms[j % 2]], states[order[j]])
        events = []
        for j, i in enumerate(order):
            for k in arms[:: (-1) ** (j + rep)]:
                ms, y = measure(reader, model[k], states[i])
                events.append(
                    dict(i=i, k=k, y=y, ms=ms, diff=bool(y != predictions[k][i]))
                )
        print(rep, load_s, first, sum(x["diff"] for x in events), flush=True)
        trials.append(dict(lead=lead, load_s=load_s, first_ms=first, events=events))
        del reader, model
    write(D / "trials.json", trials)


if __name__ == "__main__":
    main()
