"""Fixed local adapters. No route uses a gold label as input."""

import json
import os
import sys
import importlib.metadata
from time import perf_counter
import numpy as np
import torch
from r103_unified import ROOT, K, D, HEADS, read, write, sha, verify, load, msg
from enterprise_router.runtime import (
    LABELS,
    load_questions,
    load_agent,
    encode_rows,
    raw_logits,
    load_deployment_policy,
    apply_policy,
    synchronize,
)
from validate_short_evidence_binding import datasets, ARCHIVE
from validate_frozen_encoder import fit_readout, embed
from r65_signals import signals
from r77_binding import signals as bind
from r87_features import features, clean
from r53_features import design

# Only the dependency vegaml is needed from the isolated historical comparison.
sys.path.append(str(ROOT / "checkpoints/r47/lib"))
from r48_reader import Reader, state
from r88_fit import model
from r59_predict import infer
from r49_heads import actions

BASE = ROOT / "checkpoints/run-3"
E3 = K / "rebuild/e3-v3-seed73-rebuild"
MIX = K / "mixed.npz"


def init():
    assert (
        torch.backends.mps.is_available()
        and importlib.metadata.version("laya") == "0.3.21"
    )
    assert LABELS == ("retrieve", "skip", "clarify") or list(LABELS) == [
        "retrieve",
        "skip",
        "clarify",
    ]
    torch.set_num_threads(2)
    os.environ["RUN3"] = str(BASE)
    verify()


def fitmix():
    a = load_agent(BASE, "mps")
    sets, inputs = datasets(a, read(ARCHIVE))
    r = sets["mixed"]
    t = perf_counter()
    x = embed(a, r)
    elapsed = perf_counter() - t
    readout = fit_readout(x, r)
    bias = readout(np.zeros((1, x.shape[1])))
    w = readout(np.eye(x.shape[1])) - bias
    np.savez(MIX, w=w, b=bias)
    v = embed(a, sets["short"])
    assert np.allclose(readout(v), v @ w + bias, atol=1e-10, rtol=0)
    write(
        D / "mixed.json",
        dict(
            rows=len(r),
            requests=len({j["request_id"] for j in r}),
            inputs=inputs,
            penalty=0.001,
            sha=sha(MIX),
            embedding_s=elapsed,
            seconds=perf_counter() - t,
            lock=sha(D / "lock.json"),
        ),
    )


def lex(k, q, h):
    if k in ("R62", "R72"):
        return signals(q, h, "full" if k == "R62" else "new")
    if k == "R82":
        return bind(q, h, "inter-bind")
    return features(q, h, "scope")


def query(k, q):
    return clean(q, "scope") if k in ("R92", "R102") else q


def head(k):
    path = ROOT / "checkpoints" / k.lower() / (HEADS[k] + ".npz")
    assert (
        sha(path) == read(D.parent / k.lower() / "fit.json")["models"][HEADS[k]]["sha"]
    )
    with np.load(path, allow_pickle=False) as data:
        d = dict(data)
    u, s = d.pop("u"), d.pop("s")
    m = model(len(u), "split" if k in ("R92", "R102") else "shared")
    m.load_state_dict({name: torch.tensor(x) for name, x in d.items()})
    return "chain", u, s, m.eval()


class Router:
    def __init__(self, k):
        t = perf_counter()
        self.k = k
        self.path = E3 if k == "E3" else BASE
        if k in HEADS:
            self.head = head(k)
            self.reader = Reader("B", "mps")
            self.agent = self.reader.agent
        else:
            self.agent = load_agent(self.path, "mps")
            self.questions = load_questions(self.path / "schema.json")
            if k == "mix":
                assert sha(MIX) == read(D / "mixed.json")["sha"]
                with np.load(MIX, allow_pickle=False) as z:
                    self.w, self.b = z["w"], z["b"]
        self.tok = self.agent.tok
        assert str(next(self.agent.model.encoder.parameters()).dtype) == "torch.float32"
        synchronize("mps")
        self.load = perf_counter() - t

    def predict(self, pairs):
        k = self.k
        if k in HEADS:
            x = self.reader.encode([state([query(k, q)]) for h, q in pairs])[0]
            t = perf_counter()
            z = design(
                "QL", x, np.asarray([lex(k, q, h) for h, q in pairs], np.float32)
            )
            p = infer(self.head, z)
            assert np.allclose(p.sum(1), 1.0, atol=1e-5)
            result = "".join("RDTC"[j] for j in actions(p))
        else:
            rows = [dict(state=msg(h, q), label=LABELS[0]) for h, q in pairs]
            if k == "mix":
                x = embed(self.agent, rows)
                t = perf_counter()
                p = x @ self.w + self.b
            else:
                a = self.agent
                items = encode_rows(
                    a, self.questions, rows, a.cfg["max_len"], a.cfg["head_max_len"]
                )
                assert not any(i["state_truncated"] for i in items)
                logits, _ = raw_logits(a, items, batch_size=len(items))
                t = perf_counter()
                p = logits.numpy()
            result = "".join("RSC"[j] for j in p.argmax(1))
        assert np.isfinite(p).all()
        return result, p, 1000 * (perf_counter() - t)


def run(k):
    r = Router(k)
    rows = load()

    def batch(pairs):
        step = 16 if k in HEADS or k == "mix" else 4
        out = [r.predict(pairs[i : i + step]) for i in range(0, len(pairs), step)]
        return "".join(v[0] for v in out), np.concatenate([v[1] for v in out])

    t = perf_counter()
    y, scores = batch([(v["h"], v["q"]) for v in rows])
    elapsed = perf_counter() - t
    record = dict(
        arm=k,
        device="mps",
        dtype="fp32",
        torch=str(torch.__version__),
        laya=importlib.metadata.version("laya"),
        sha=sha(r.path / "model.safetensors"),
        lock=sha(D / "lock.json"),
        pred=y,
        load=r.load,
        seconds=elapsed,
    )
    if k not in HEADS:
        short = [
            json.loads(v)
            for v in (ROOT / "data-v3/validation.jsonl").read_text().splitlines()
        ]
        # Keep full dialogue for the legacy anchor, including assistant turns.
        if k == "mix":
            p = embed(r.agent, short) @ r.w + r.b
        else:
            a = r.agent
            items = encode_rows(
                a, r.questions, short, a.cfg["max_len"], a.cfg["head_max_len"]
            )
            p = raw_logits(a, items, batch_size=4)[0].numpy()
        record["anchor"] = [
            int(
                sum(
                    v["label"] == label and j == i
                    for j, v in zip(p.argmax(1), short, strict=True)
                )
            )
            for i, label in enumerate(LABELS)
        ]
        record["anchor_actions"] = "".join("RSC"[i] for i in p.argmax(1))
        if k == "run3":
            rule = load_deployment_policy(BASE / "policy.json")
            assert not rule["enabled"]
            record["default"] = "".join(
                "RSC"[LABELS.index(apply_policy(p, rule, LABELS[j]))]
                for p, j in zip(
                    torch.from_numpy(scores).softmax(1).tolist(),
                    scores.argmax(1),
                    strict=True,
                )
            )
    if k in HEADS:
        from r94_panel import load as historical

        old = historical()["lang"]
        a, p = batch([(v["h"], v["q"]) for v in old])
        path = D.parent / k.lower() / "lang-p.npz"
        with np.load(path, allow_pickle=False) as f:
            legacy = f[HEADS[k]]
        record["historical"] = dict(
            n=len(a),
            sha=sha(path),
            max_abs=float(abs(p - legacy).max()),
            changed=int((actions(p) != actions(legacy)).sum()),
        )
        print(k, record["historical"], flush=True)
    np.save(D / (k + ".npy"), scores, allow_pickle=False)
    write(D / (k + ".json"), record)
    print(k, record.get("anchor"), len(y), round(elapsed, 2), flush=True)


if __name__ == "__main__":
    init()
    if sys.argv[1] == "fit":
        fitmix()
    else:
        run(sys.argv[1])
