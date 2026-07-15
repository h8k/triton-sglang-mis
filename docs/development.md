# Development and testing

## Local CPU environment

Python 3.12 is the supported development interpreter.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements/cpu.txt
PATH="$PWD/.venv/bin:$PATH" make check
```

`make check` runs formatting checks, lint, bytecode compilation, local Markdown
link validation, and all unit tests. It does not require Docker, CUDA, Triton,
or a model download.

To apply formatting:

```bash
PATH="$PWD/.venv/bin:$PATH" make format
```

## Real Triton without a GPU

On a Linux Docker host:

```bash
.venv/bin/python -m pip install -r requirements/triton-cpu.txt
PATH="$PWD/.venv/bin:$PATH" make test-triton-cpu
```

The suite pulls the pinned official Triton image, loads the canonical
standalone model repository, and talks to a deterministic fake SGLang server.
It verifies:

- healthy BF16 traffic at concurrency eight and the 500-item boundary;
- invalid dtype and item-count rejection;
- one-reset retry and two-reset retry exhaustion;
- downstream 503 and timeout behavior;
- malformed body and response metadata rejection;
- downstream process replacement, outage, and recovery;
- Triton model unload/load; and
- post-recovery concurrency across all eight model instances.

This suite is a protocol and lifecycle test, not a performance benchmark. The
fake server does not run SGLang, CUDA, or a checkpoint.

## GPU suites

Against a running integrated-backend Triton instance:

```bash
TRITON_URL=localhost:8000 \
TRITON_GRPC_URL=localhost:8001 \
METRICS_URL=http://localhost:8002/metrics \
MODEL_REPOSITORY="$PWD/model_repository" \
SERVER_LOG=/path/to/triton.log \
TRITON_PID="$TRITON_PID" \
RUN_FAULT_TESTS=1 \
  bash ci/run_gpu_tests.sh
```

RunPod-based GPU tests require a minimally scoped `RUNPOD_API_KEY`, a dedicated
SSH key, and repository access while `sglang_backend` remains private. Review
spend limits and guaranteed cleanup before provisioning an ephemeral runner.

## Test pyramid

| Layer | GPU | Purpose |
| --- | ---: | --- |
| Ruff, compile, link check | No | Source and documentation integrity |
| Unit tests | No | Protocol, adapter, health, retry, benchmark helpers |
| Real Triton fault suite | No | Official runtime load and recovery boundary |
| Functional/metrics/lifecycle | Yes | Real model and backend behavior |
| Accuracy | Yes | Target-checkpoint numerical parity |
| Soak/fault | Yes | Scheduler death, cleanup, RSS, long concurrency |

## Benchmark changes

Performance claims must include raw JSON/CSV output, exact image digests,
hardware, driver, model, request distribution, warmup, sample size, and
concurrency. Keep host-specific reports under `docs/benchmarks/`; do not turn
one host observation into a CI threshold.

Generated logs, model caches, virtual environments, and benchmark artifacts
must remain untracked. Run `git status --short` before committing.

## Pull requests

Keep changes scoped and include:

1. the behavior or contract changed;
2. the reason and expected operational impact;
3. CPU checks run locally;
4. GPU evidence when engine behavior changes; and
5. migration notes for wire, tensor, image, or environment-variable changes.
