"""Replay run-3 CPU validation and HTTP contracts on the GCE evidence host."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

from enterprise_router.evaluate import evaluate_one
from enterprise_router.runtime import LABELS, load_questions, read_rows

CHECKPOINT = Path("checkpoints/run-3")
EVIDENCE = Path("evidence")
DEVICE = "cpu"
SINGLE_REQUEST = "按公司运维手册说明生产回滚步骤"


def record(name, result):
    (EVIDENCE / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_route(result):
    assert result["model_choice"] in LABELS, result
    assert result["action"] in LABELS, result
    assert set(result["probabilities"]) == set(LABELS), result
    values = result["probabilities"].values()
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in values), result
    assert abs(sum(values) - 1) <= 0.001, result
    assert result["rag_dispatch_count"] == result["external_rag_call_count"] == 0, result
    if result["model_choice"] == "skip":
        assert result["action"] == "retrieve" and result["fallback_used"], result


def cli():
    start = time.monotonic()
    proc = subprocess.run(
        ["./run.sh", "infer", "--model", str(CHECKPOINT), "--device", DEVICE,
         "--text", SINGLE_REQUEST], check=True, capture_output=True, text=True, timeout=90,
    )
    latency = time.monotonic() - start
    result = json.loads(proc.stdout)
    check_route(result)
    assert result["device"] == DEVICE and result["auto_skip_enabled"] is False, result
    record("cli.json", {"request": SINGLE_REQUEST, "cold_process_to_exit_seconds": latency,
                        "response": result, "stderr": proc.stderr})


def http():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None, timeout=5):
        request = Request(base + path, data=None if body is None else json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    with (EVIDENCE / "api-server.log").open("w", encoding="utf-8") as log:
        start = time.monotonic()
        proc = subprocess.Popen(
            ["./run.sh", "serve", "--model", str(CHECKPOINT), "--device", DEVICE, "--port", str(port)],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            while True:
                if proc.poll() is not None or time.monotonic() - start > 80:
                    raise RuntimeError("API failed to become available, see api-server.log")
                try:
                    status, health = call("/health", timeout=1)
                    if status == 200:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.10)
            ready = time.monotonic() - start
            assert health == {"ready": True, "device": DEVICE}, health
            valid_states = [
                [{"role": "user", "content": SINGLE_REQUEST}],
                [{"role": "user", "content": "解释什么是 HTTP 缓存。"}],
                [{"role": "user", "content": "我在测试命名空间 demo。"},
                 {"role": "assistant", "content": "收到。"},
                 {"role": "user", "content": "列出这个命名空间的 Pod。"}],
            ]
            cases = []
            for state in valid_states:
                status, result = call("/route", {"state": state})
                assert status == 200, result
                check_route(result)
                cases.append({"request": {"state": state}, "status": status, "response": result})
            for body in ({"state": []}, {"state": valid_states[0], "schema": {}}):
                status, result = call("/route", body)
                assert status == 422, result
                cases.append({"request": body, "status": status, "response": result})
            record("api.json", {"bind": "127.0.0.1", "cold_process_to_health_seconds": ready,
                                "health": health, "route_cases": cases})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def validation():
    started = time.monotonic()
    default_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    assert torch.get_num_threads() == 2, torch.get_num_threads()
    assert torch.version.cuda is None, torch.version.cuda
    rows = read_rows(Path("data-v3/validation.jsonl"), "validation")
    assert len(rows) == 240 and len({row["id"] for row in rows}) == 240
    long_rows = [json.loads(line) for line in Path("data-v3-long/validation.jsonl").read_text().splitlines()]
    assert len(long_rows) == 80 and all(row["split"] == "validation" for row in long_rows)
    args = SimpleNamespace(device=DEVICE, split="validation", batch_size=4, max_len=256,
                           head_max_len=128, warmup=5)
    result = evaluate_one("trained", CHECKPOINT, DEVICE, load_questions(CHECKPOINT / "schema.json"),
                          {"validation": rows}, args)
    assert result["raw_forward"]["n"] == len(rows) == len(result["predictions"])
    assert result["forward_timing"]["calls"] == 60
    assert result["deployment_timing"]["calls"] == 240
    result["data_scope"] = {
        "scored": "data-v3/validation.jsonl, 240 AI-authored synthetic requests",
        "long_data": "data-v3-long/validation.jsonl, 80 rows inventoried only",
        "train_calibration_test_challenge_read": False,
    }
    result["measurement"] = {
        "precision": "fp32",
        "torch_default_threads_before_override": default_threads,
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_cpu_interop_threads": torch.get_num_interop_threads(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds_load_and_validation_excluding_python_imports": time.monotonic() - started,
        "forward_scores_finite": True,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    record("validation.json", result)
    print(json.dumps({"n": result["raw_forward"]["n"],
                      "raw_accuracy": result["raw_forward"]["accuracy"],
                      "policy_accuracy": result["deployment_policy"]["accuracy"],
                      "warm_p95_ms": result["deployment_timing"]["p95_ms"],
                      "peak_rss_kib": result["measurement"]["peak_rss_kib"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cli", "http", "validation"))
    mode = parser.parse_args().mode
    {"cli": cli, "http": http, "validation": validation}[mode]()
