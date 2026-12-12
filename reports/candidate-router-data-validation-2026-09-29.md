# Candidate router data independent validation

Date: 2026-09-29 (Asia/Shanghai)

## Final result

- Focused candidate-data tests: 13/13 passed.
- Guarded related offline tests: 40/40 passed; total independently executed:
  53 tests.
- Offline audit: passed.
- Independent rebuild: all artifact hashes and the manifest matched the formal
  data directory byte for byte.
- Final manifest SHA-256:
  `605c297491487963fe0461caedd87fa0b2d030419ba4fcb1e2a0c60c8876a1b3`.
- Request schema/provenance coverage checked independently for all 3,234
  request rows and 3,234 provenance rows.
- No family, conversation, source-group, or normalized-exact-content component
  crosses a split.
- Instrumented file access confirmed that the legacy adapter opened only
  train, validation, and calibration; it did not open test or challenge.

## Defects found and corrected during validation

1. Screening findings were emitted in source traversal order during build and
   split traversal order during audit. The same findings therefore caused a
   false `saved audit mismatch`. Findings are now sorted by request ID and
   category; a regression test covers reversed input order.
2. FollowBench English and Chinese releases do not use reliably parallel
   `example_id` values. A translated XSum/BBC document appeared in validation
   in English and train in Chinese despite passing field-level isolation. The
   final v1 pool imports only Chinese FollowBench and uses IFEval for English
   coverage. The before state had 12 repeated email findings across train and
   validation; the corrected state has six findings in one train family.
3. Public-source revisions were initially constants in the registry. They are
   now observed from each local Git checkout at build time; non-Git inputs
   record `null`, while file SHA-256 remains authoritative.

## Final population

| Measure | Count |
|---|---:|
| requests | 3,234 |
| connected groups | 1,276 |
| train | 2,046 |
| validation | 539 |
| calibration-fit | 329 |
| calibration-cert | 320 |
| project data-v3 | 1,800 |
| FollowBench Chinese | 893 |
| IFEval | 541 |
| explicitly excluded empty FollowBench rows | 15 |

## Remaining limitations

- Semantic-nearest-neighbour and template-skeleton leakage detection is not yet
  implemented; the current guarantee covers declared relations and normalized
  exact content.
- `document_id` and `repo_id` are null in the current sources. Their contracts
  and isolation logic are tested, but this pool does not demonstrate real
  document/repository grouping.
- Upstream licence notices are recorded. Underlying task-source redistribution
  and citation requirements have not received independent legal review.
- The six email findings are public BBC contact addresses in quoted benchmark
  text. Their retention was manually reviewed, but the scan is not a general
  privacy guarantee.
- Outcome count remains zero, so supervised candidate routing training is not
  ready until the frozen candidate catalog is executed.
