# GPU server training handoff

This runbook covers the candidate-conditioned LLM router. For Laya E3 seed73
weight restoration and verification, see the [research model card](../../reports/model-card-v3.md#本地复现和恢复).

The current development handoff contains 300 synthetic train/validation requests
from 28 families and 0 of 1,200 observed candidate outcomes. The historical public
pairing reached 81/120 against a 96/120 gate. Review and execution authorization
are still pending for new GPU work. [Development record](../../reports/validation-implementation-2026-11-29.md#候选-llm-新合成开发面板) · [Next-stage gates](../plans/2026-09-30-post-screen-next-gates.md)

## Inputs required from the server owner

- SSH host, port, user, and the approved authentication method;
- GPU model/count/VRAM, CPU RAM, free disk, operating system, and CUDA driver;
- whether outbound package/model downloads are allowed;
- approved workspace path and retention policy;
- the frozen candidate model catalog and which candidates are local versus
  paid APIs;
- GPU-hour and API-cost ceilings plus explicit stop conditions.

Secrets must be supplied through the server's secret mechanism. They must not
be written to the repository, command ledger, environment snapshot, or result
JSON.

## Stage gates

1. **Inventory only.** Record OS, GPU/driver/CUDA, Python, package lock,
   repository commit, free resources, and clock. Do not install or train yet.
2. **Transfer and verify.** Copy the code and the allowlisted synthetic panel
   files below. Compare against the sender's frozen manifest hash, then run the
   development-only audit.
3. **Freeze protocol.** Freeze candidate catalog, outcome schema, evaluators,
   prices, seeds, repeats, experiment matrix, budgets, and stop rules.
4. **Collect outcomes.** Run only train/validation requests first. Preserve
   success and failure statuses separately; do not turn execution failures into
   quality failures. Keep raw timing boundaries and usage.
5. **Pilot.** Run a small end-to-end pilot, validate logs/checkpoints/restart,
   and estimate full cost before the experiment matrix.
6. **Train and select.** Train on train outcomes only. Select checkpoints and
   hyperparameters on validation only. Failed experiments remain in the ledger.
7. **Calibrate.** Fit temperature/policy on calibration-fit. Freeze it, then
   evaluate calibration-cert without retuning.
8. **Independent evaluation.** Construct and hash-freeze a new shadow test
   before opening it. Use it once for the final frozen system. The current pool
   deliberately has no shadow test.
9. **Package evidence.** Export hashes, source commit, environment, commands,
   stdout/stderr, seeds, device/precision, warm/cold latency, memory, metrics,
   failures, and final decision. Do not call this production or customer
   acceptance evidence.

## Per-run record layout

```text
artifacts/training-runs/<run-id>/
  environment.json
  protocol.json
  commands.jsonl
  events.jsonl
  stdout.log
  stderr.log
  data-manifest.json
  candidate-catalog.json
  outcome-manifest.json
  checkpoints/
  metrics/
  verification.json
  decision.md
```

Each command event records UTC and local timestamps, exit code, wall time,
repository SHA, dataset manifest SHA, device, precision, and output hashes.
Warm/cold timing is reported separately. Interrupted runs keep their partial
artifacts and an explicit terminal status.

## Initial server acceptance checks

For the current preflight, transfer the required code, dependency lock and tests
plus these seven paths from `data/candidate-router-v1/candidate-target-development-v1`.
Preserve their relative paths on the receiving host.

```text
manifest.json
requests/train.jsonl
requests/validation.jsonl
fixtures.jsonl
answerability.jsonl
rubrics.jsonl
verifiers.jsonl
```

Calibration, test, challenge and the full request/provenance pool remain outside
this transfer. The legacy `--data-dir` audit reads the full pool, including
calibration partitions, and applies only to separately authorized full-pool audits.

```bash
nvidia-smi
python3 --version
git rev-parse HEAD
panel=data/candidate-router-v1/candidate-target-development-v1
PYTHONPATH=src .venv/bin/python scripts/audit_candidate_router_data.py \
  --development-panel "$panel" \
  --expected-manifest-sha256 870b1fae26777fb8d600d5249464d7ba1258da16eb6a3552891f1464b39fb07a
PYTHONPATH=src .venv/bin/python -m unittest tests.test_candidate_data -q
```

The audit checks all six data hashes, train/validation isolation, sidecar IDs,
and the zero-outcome snapshot. Copy the manifest digest from the frozen local
record for any newly authorized panel revision. Create the Linux environment
after inventorying the GPU and CUDA compatibility.

## Historical hard-seed 4B reproduction

The 4B/9B hard-seed runs already completed at 11/60 and 16/60. Their recorded
results are 60/60 executions per model. A new reproduction needs its own approved
runtime, budget and stop conditions, as well as the historical seed and plan
files. The following 4B reference command uses a fresh output directory and the
original outer timeout. [Hard-seed results](../../reports/hard-seed-v1-results-2026-09-29.md)

```bash
timeout 1250s env PYTHONPATH=src .venv-inference/bin/python \
  scripts/run_hard_candidate_seed.py \
  --seed data/candidate-router-v1/hard-seed-v1 \
  --schemas schemas/candidate-router \
  --run-plan data/candidate-router-v1/run-plans/hard-seed-v1-l0-qwen35-4b-v1.json \
  --model-path /absolute/path/to/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --output /tmp/laya-hard-seed-v1-4b-reproduction
```

Do not download or run 9B before evaluating the frozen gate. Run 9B only when
the 4B result has at least six semantic failures across at least two domains.
An exit caused by the outer timeout remains an interrupted infrastructure run;
preserve its incremental outcomes and do not classify missing rows as model
failures.
