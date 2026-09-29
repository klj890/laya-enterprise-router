"""Real resident-checkpoint HTTP contract smoke; not an accuracy benchmark."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:18082")
parser.add_argument("--output", default="reports/api-smoke.json")
args = parser.parse_args()
deadline = time.monotonic() + 45
while True:
    try:
        health = json.load(urllib.request.urlopen(args.url + "/health", timeout=2))
        assert health["ready"] and health["device"] == "mps"
        break
    except (urllib.error.URLError, TimeoutError):
        if time.monotonic() >= deadline:
            raise
        time.sleep(0.2)
cases = [
    "按公司运维手册说明生产回滚步骤。",
    "解释 Python 列表与元组的区别。",
    "那个方案能用吗？",
]
results = []
for text in cases:
    request = urllib.request.Request(args.url + "/route",
        data=json.dumps({"state": [{"role": "user", "content": text}]}).encode(),
        headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    answer = json.load(urllib.request.urlopen(request, timeout=30))
    assert answer["action"] in {"retrieve", "skip", "clarify"}
    assert answer["model_choice"] in {"retrieve", "skip", "clarify"}
    assert set(answer["probabilities"]) == {"retrieve", "skip", "clarify"}
    results.append({"text": text, "answer": answer, "http_ms": (time.perf_counter() - start) * 1000})
invalid = urllib.request.Request(args.url + "/route", data=b'{"state":[]}', headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(invalid, timeout=5)
    raise AssertionError("Empty state accepted")
except urllib.error.HTTPError as error:
    assert error.code == 422
report = {"scope": "real checkpoint HTTP smoke; first call cold, not accuracy/latency benchmark",
          "health": health, "cases": results, "invalid_state_status": 422}
Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(report, ensure_ascii=False))
