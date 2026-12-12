# Candidate-conditioned router data preparation

Date: 2026-09-29 (Asia/Shanghai)

## Outcome

This run produced a reproducible **request-only pool** for candidate-conditioned
LLM routing. It is not yet a supervised router training set: no candidate model
has been executed, so the observed outcome count is zero and
`training_ready=false` is intentional.

The pool contains 3,234 valid requests in 1,276 connected groups:

| Split | Requests | Permitted use |
|---|---:|---|
| train | 2,046 | Fit router parameters after outcomes exist |
| validation | 539 | Select model/hyperparameters |
| calibration-fit | 329 | Fit temperature/policy thresholds after model selection |
| calibration-cert | 320 | Certify the frozen calibration policy |

Source counts are 1,800 project-local AI-authored synthetic scenarios, 541
IFEval requests, and 893 Chinese FollowBench requests. Fifteen FollowBench records
with empty instructions were excluded explicitly rather than repaired or
fabricated.

## Data boundaries

- Only `data-v3/train.jsonl`, `data-v3/validation.jsonl`, and
  `data-v3/calibration.jsonl` were imported. Existing test/challenge data were
  neither imported nor hashed by the builder.
- Old RAG labels, label reasons, expected execution, FollowBench targets, and
  IFEval constraint metadata exist only in `provenance/records.jsonl`. The
  strict request schema rejects them from model-input rows.
- Family, conversation, document, repository, upstream source group, and
  normalized duplicate text form transitive connected components. A component
  cannot cross splits.
- FollowBench levels 0–5 for the same base example remain together. Only its
  Chinese release is imported: English/Chinese `example_id` values are not
  reliable parallel identifiers, and importing both produced a detected
  translated-document leak between train and validation. IFEval supplies the
  English instruction-following coverage.
- The public-source split is deterministic from SHA-256 of sorted component
  request IDs. Existing train/validation membership remains fixed; existing
  calibration components are deterministically divided into fit/cert pools.
- No shadow test has been constructed. No empty outcome file or synthetic
  winner label was created.

## Source and licence record

| Source | Frozen revision | Recorded licence boundary |
|---|---|---|
| project `data-v3` | input file SHA-256 values in manifest | local AI-authored synthetic scenarios; not customer records |
| IFEval | `d36068b845da4c2b24927fee2cea1e6ef98dadda` | upstream Google Research source notice: Apache-2.0 |
| FollowBench | `6278f4c1377b4eafab737267b8b21acd52ea0e52` | upstream repository Apache-2.0; underlying task sources not independently reviewed |

LLMRouterBench was not imported because a repository licence could not be
confirmed during this preparation run.

## Screening review

Automated pattern screening found no private-key or credential-token pattern.
It flagged six rows for email addresses. Manual inspection showed that all six
are the same two public BBC contact addresses repeated across the Chinese
levels of a FollowBench/XSum example. They were retained as quoted
public benchmark text. This is a scoped screening decision, not a guarantee
that the data contains no personal information.

## Reproduction

The normalized artifacts and their SHA-256 values are recorded in
`data/candidate-router-v1/manifest.json`. With the two upstream repositories
checked out at the frozen revisions, rebuild with:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_candidate_router_data.py \
  --data-v3 data-v3 \
  --ifeval-input /path/to/google-research/instruction_following_eval/data/input_data.jsonl \
  --followbench-root /path/to/FollowBench \
  --output /empty/path/candidate-router-v1

PYTHONPATH=src .venv/bin/python scripts/audit_candidate_router_data.py \
  --data-dir /empty/path/candidate-router-v1
```

The output manifest intentionally records logical source paths and content
hashes, not machine-specific absolute paths.

## Remaining gate

Before router training, freeze the candidate catalog, model revisions,
reasoning-effort choices, deployment/quantization settings, rubrics, price
snapshot, repeat count, GPU-hour/API budget, and stop conditions. Then execute
each permitted request-candidate pair and append real outcomes conforming to
`schemas/candidate-router/outcome.schema.json`. Unknown usage, timing, quality,
or cost remains `null`, never zero.
