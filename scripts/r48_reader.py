"""Portable offline encoders for R48–52. No training and no label-dependent input."""

from pathlib import Path
import hashlib
import json
import os
from time import perf_counter
import sys
import numpy as np
import torch
import laya
from laya.common import serialize_state

OUT = Path("evidence")
OUT.mkdir(exist_ok=True)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    with Path(p).open("x") as f:
        json.dump(d, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def state(parts):
    return serialize_state([dict(role="user", content=t) for t in parts if t])


def keys(r):
    q, h = r["q"], r["h"]
    return state([q]), state([h]) if h else "", state([h, q])


class Reader:
    def __init__(self, arm, device):
        t = perf_counter()
        self.arm = arm
        self.device = device
        self.sizes = []
        if arm == "B":
            p = Path(os.environ["RUN3"]).resolve()
            assert (
                sha(p / "model.safetensors")
                == "bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9"
            )
            self.agent = laya.Agent(str(p), device=device)
            self.tok = self.agent.tok
            self.encoder = self.agent.model.encoder.eval()
            self.dtype = str(next(self.encoder.parameters()).dtype)
        else:
            assert arm == "V"
            from vegaml._common import build_prompt

            self.build = build_prompt
            self.agent = laya.Agent(
                vegaml=str(Path("vega").resolve()),
                backbone=str(Path("Qwen3.5-0.8B").resolve()),
                device=device,
                fitted=False,
            )
            self.vega = self.agent.vega
            self.engine = self.vega.engine
            self.tok = self.engine.perc.tok
            self.dtype = str(next(self.engine.perc.model.parameters()).dtype)
            self.q = read("schema.json")["rag_action"]
            self.question = self.engine._internal(self.q)
            self.projection = np.random.default_rng(4801).choice(
                [-1.0, 1.0], (1024, 768)
            ).astype("float32") / np.float32(np.sqrt(768))
        sync()
        self.load = perf_counter() - t

    def pack(self, text):
        c = self.engine.cfg
        ids, sp = self.build(
            self.tok,
            text,
            self.question,
            c["max_len"],
            option_order=[0, 1, 2],
            opt_max_tokens=c["opt_max_tokens"],
            query_first_max_state=c["query_first_max_state"],
        )
        assert len(ids) < c["max_len"]
        return dict(ids=np.asarray(ids, dtype=np.int32), spans=sp)

    @torch.inference_mode()
    def encode(self, texts):
        if self.arm == "B":
            inputs = self.tok(
                texts, add_special_tokens=True, padding=True, return_tensors="pt"
            )
            mask = inputs["attention_mask"]
            self.sizes.append([len(texts), int(mask.sum()), mask.numel()])
            assert mask.shape[1] <= 256, ("would truncate", mask.shape[1])
            x = self.encoder(
                input_ids=inputs["input_ids"].to(self.device),
                attention_mask=mask.to(self.device),
            ).last_hidden_state.float()
            m = mask.to(self.device).unsqueeze(-1)
            raw = ((x * m).sum(1) / m.sum(1)).cpu().numpy()
            small = raw
        else:
            items = [self.pack(t) for t in texts]
            lens = [len(t["ids"]) for t in items]
            self.sizes.append([len(items), sum(lens), len(items) * max(lens)])
            f, _ = self.engine.perc.pooled(items, prefix_min=4096)
            raw = f.float().cpu().numpy().reshape(len(items), -1)
            small = f[:, -1, 0].float().cpu().numpy() @ self.projection
        assert np.isfinite(raw).all()
        return small / np.maximum(
            np.linalg.norm(small, axis=1, keepdims=True), 1e-9
        ), raw


def views(rows, bank):
    z = np.zeros(768, dtype="float32")
    return np.stack(
        [
            np.concatenate(
                [
                    bank[q],
                    bank[h] if h else z,
                    bank[j],
                    np.array([bool(h)], dtype="float32"),
                ]
            )
            for q, h, j in map(keys, rows)
        ]
    )


def prepare(arm, part, device):
    doc = read(part + ".json")
    if part == "train":
        assert set(doc) == {"train", "dev", "lang"}
    else:
        assert set(doc) == {"North", "South"}
    a = Reader(arm, device)
    texts = sorted(
        {x for g in doc.values() for r in g for x in keys(r) if x},
        key=lambda x: (len(x), x),
    )
    t = perf_counter()
    one, raw = a.encode([texts[0]])
    sync()
    first = perf_counter() - t
    official = None
    if arm == "V":
        matching = a.vega.features(texts[0], a.q)
        official = float(np.max(abs(matching - raw[0])))
        assert np.allclose(matching, raw[0], rtol=1e-4, atol=1e-4), official
    t = perf_counter()
    bank = {}
    native = {}
    batch = 16 if arm == "B" else 8
    for start in range(0, len(texts), batch):
        block = texts[start : start + batch]
        x, y = a.encode(block)
        for s, v, w in zip(block, x, y, strict=True):
            bank[s], native[s] = v, w
        if start % (batch * 100) == 0:
            print(
                arm, part, start, len(texts), round(perf_counter() - t, 1), flush=True
            )
    sync()
    duration = perf_counter() - t
    probe = {}
    for j in (0, len(texts) // 2, len(texts) - 1):
        check, _ = a.encode([texts[j]])
        probe[j] = float(check[0] @ bank[texts[j]])
    meta = dict(
        arm=arm,
        data=sha(part + ".json"),
        code=sha(__file__),
        device=device,
        dtype=a.dtype,
        torch=str(torch.__version__),
        load_s=a.load,
        first_s=first,
        seconds=duration,
        raw_width=raw.shape[1],
        texts=len(texts),
        cos=probe,
        official_diff=official,
        max_padded_tokens=max(p // n for n, v, p in a.sizes),
        counts=np.sum(a.sizes, axis=0).tolist(),
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        files={},
    )
    for k, rs in doc.items():
        path = f"{arm}-{k}.npz"
        np.savez(
            path, x=views(rs, bank), raw=np.stack([native[keys(r)[2]] for r in rs])
        )
        meta["files"][path] = sha(path)
    save(OUT / f"{arm}-{part}.json", meta)
    print(arm, meta, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(*sys.argv[1:])
