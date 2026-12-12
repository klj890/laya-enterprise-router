# GPU server bootstrap record

Date: 2026-09-29 (Asia/Shanghai)

Remote target: `root@px-cloud1.matpool.com:27887`

## Scope

This stage initialized and verified an isolated GPU development environment. It
did not start formal model training, execute paid APIs, construct candidate
outcomes, or read the existing test/challenge partitions.

## Storage layout

- Ephemeral working copy and environment:
  `/root/laya-enterprise-router`
- Persistent MatPool evidence:
  `/mnt/laya-enterprise-router-evidence/bootstrap-20260929`
- The root overlay has 200GB capacity and 193GB free after setup.
- The persistent `/mnt` mount has 5GB capacity. It stores the compact source/data
  snapshot, manifests and logs; it cannot hold all checkpoints from a 40-run
  matrix.

MatPool documents that `/mnt` survives instance release, while un-snapshotted
local instance changes do not. Finalist checkpoints and compact evidence must
therefore be copied to `/mnt`; transient checkpoints remain on the root disk and
are subject to an explicit retention policy.

## Environment

| Item | Verified value |
|---|---|
| OS | Ubuntu 22.04, Linux 5.15, x86_64 |
| GPU | 1 × NVIDIA A100-PCIE-40GB |
| GPU memory | 40,960 MiB |
| Compute capability | 8.0 |
| Driver | 610.57.04 |
| Python | 3.13.15 |
| PyTorch | 2.11.0+cu130 |
| PyTorch CUDA runtime | 13.0 |
| cuDNN | 9.19.0 |
| Project | editable install, `laya==0.3.21` |

The isolated environment is `/root/laya-enterprise-router/.venv` and occupies
approximately 5.1GB. `pip check` reported no broken requirements. The installed
top-level versions were reconciled against `requirements.lock.txt`; PyTorch's
CUDA runtime dependencies are additionally captured in `pip-freeze.txt` and
`conda-explicit.txt` on the persistent volume.

## Verification

- CUDA available: yes; one device detected.
- CUDA functional smoke: 2048×2048 FP16 matrix multiplication passed.
- Smoke wall time: 0.446 seconds. This is only a functional smoke measurement,
  not a training or serving latency benchmark.
- Smoke peak allocated GPU memory: 54,657,024 bytes.
- Candidate data audit: passed, 3,234 requests and 1,276 connected groups.
- Candidate-data unit tests: 13/13 passed.
- Guarded related regression tests: 40/40 passed.
- Dataset manifest SHA-256:
  `605c297491487963fe0461caedd87fa0b2d030419ba4fcb1e2a0c60c8876a1b3`.
- Environment JSON SHA-256:
  `2b63a81ee2f14470372410d0b33ef8a4271f567ef73817d88ad80e56fa150d3d`.
- Persistent source/data archive SHA-256:
  `e2bd1782af3212ebcbe83052d4c7079ebb570514031f5fcfda007997eb8942f1`.

The first environment-snapshot attempt failed before tests because the script
read a nonexistent `compute_capability` attribute from PyTorch device
properties. It was corrected to use the `major` and `minor` fields, synced, and
the full verification sequence was rerun successfully. The failed attempt
remains visible in the bootstrap log history.

## Evidence files

The persistent directory contains:

```text
candidate-tests.log
checksums.txt
conda-create.log
conda-explicit.txt
cuda-smoke.log
data-audit.log
environment.json
git-head.txt
git-status.txt
pip-check.log
pip-freeze.txt
pip-install.log
pip-lock-reconcile.log
project-source-data.tar.gz
regression-tests.log
storage.txt
usage.txt
```

The archive excludes the 5.1GB environment and historical checkpoints. It
contains the synchronized source, request data, schemas, plans and reports.

## Remaining gate before training

The server is technically ready for CUDA work, but supervised candidate-router
training is still blocked by `outcome_count=0`. Before starting formal compute,
freeze the candidate catalog, exact model/reasoning configurations, rubric and
price versions, request-candidate sampling matrix, repeat count, GPU-hour/API
budget, checkpoint retention and stop conditions. Then run a bounded outcome
collection pilot before opening the 40-run experiment budget.
