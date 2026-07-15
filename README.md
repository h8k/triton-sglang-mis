# Triton + SGLang multi-item scoring

This repository is a reference deployment for serving Qwen3 multi-item
scoring through NVIDIA Triton while SGLang owns the GPU:

```text
query token IDs [Q] + item embeddings [N, 1024] -> class scores [N, 3]
```

The recommended deployment runs Triton and SGLang in separate containers.
Triton is a CPU-only protocol adapter; SGLang is the only process that loads
CUDA and the model. A compact binary HTTP contract keeps each 300-item BF16
embedding request near 600 KiB instead of expanding it into roughly 5 MiB of
nested JSON floats.

This is a workload-specific reference, not a general-purpose Triton backend.
The tensor names, width, item limit, placeholder token, and classification
architecture are intentionally explicit and tested as one contract.

## Architecture

```text
client
  -> Triton HTTP/gRPC ingress
     -> CPU-only Python model (8 instances)
        -> persistent binary HTTP connection
           -> SGLang shim
              -> Engine.async_score()
                 -> one GPU
```

Process and container isolation avoid loading Triton's Python backend stub and
SGLang's native runtime into one address space. In Kubernetes, both containers
can share one Pod network namespace and communicate over loopback. See
[Architecture](docs/architecture.md) for ownership, lifecycle, and failure
semantics.

## Quick start

Requirements:

- Linux with Docker Compose;
- an NVIDIA driver and NVIDIA Container Toolkit;
- enough GPU memory for the configured model; and
- Python 3.12 for the client and CPU tests.

Start the pinned official SGLang and Triton images:

```bash
git clone https://github.com/h8k/triton-sglang-mis.git triton_sglang_mis
cd triton_sglang_mis
docker compose -f deploy/two_container/compose.yml up -d
curl --fail http://127.0.0.1:18000/v2/models/sglang_mis_rpc/ready
```

Send one BF16 request:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/triton-cpu.txt
.venv/bin/python client.py \
  --url 127.0.0.1:18000 \
  --model sglang_mis_rpc \
  --items 300 \
  --requests 1 \
  --warmups 0 \
  --embedding-format bf16-bits
```

Stop the stack with:

```bash
docker compose -f deploy/two_container/compose.yml down
```

The shared runtime files, Kubernetes probe example, environment overrides,
and fault matrix are documented in the
[deployment guide](deploy/README.md).

## Deployment choices

| Path | Intended use | Application files |
| --- | --- | ---: |
| `deploy/two_container/` + `deploy/common/` | Recommended production topology | 4 shared runtime files |
| `deploy/single_container/` + `deploy/common/` | Platforms requiring one container lifecycle | 4 shared + 3 image/supervisor files |
| `deploy/python_model_managed/` + `deploy/common/` | Experimental split lifecycle owner + 8 proxies | 4 shared + 5 controller/image files |
| `deploy/python_model_managed_single_model/` + shared components | Experimental single model owning lifecycle + inference | 4 wrapper/image files |
| `compose.rpc.yml` + `rpc_transport/` | Instrumentation and protocol development | More modular |
| `deploy/Dockerfile` + sibling `sglang_backend` repository | Integrated-worker research and legacy comparisons | Custom image |

The two-container path uses official images pinned by digest and read-only
mounts. It does not require building an application image. The
single-container path builds the SGLang runtime into Triton but keeps the two
runtimes in separate supervised processes communicating over loopback. Both
reuse the same files in `deploy/common/`; see the
[deployment comparison](deploy/README.md) for lifecycle and operational
tradeoffs. The experimental Python-model-managed path uses the same process
isolation. A single `sglang_runtime` controller instance starts and stops one
SGLang child, following the process-group cleanup pattern used by the sibling
`sglang_backend` repository. Eight separate `sglang_mis_rpc` model instances
send inference directly to that engine, so lifecycle control does not
serialize the inference data path.
For the simpler topology, `deploy/python_model_managed_single_model/` loads
only one `sglang_mis_rpc` instance that owns SGLang and handles every request.
It reduces model-management complexity but retains the previously measured
single-instance throughput ceiling near 13,000 items/s.
The generic RPC path retains detailed per-stage timings and a
reusable protocol package. The integrated-worker path is kept for the
isolation study and historical memfd comparisons; it is not the shortest
route to production.

## Wire contract

| Value | Contract |
| --- | --- |
| Query | `INT64`, 1–4,096 tokens |
| Item embeddings | BF16 bits carried as `UINT16`, shape `[1..500, 1024]` |
| Scores | `FP32`, shape `[items, 3]` |
| Prompt token count | one `INT64` |
| Internal endpoint | `POST /v1/score-binary` |
| Internal retries | one retry for connection and HTTP protocol failures |

The SGLang shim rejects malformed dimensions, truncated bodies, unsupported
dtypes, and non-finite BF16 values. The shared Triton model validates the
response shape and reconnects after a stale socket. The internal port should
never be exposed outside the Pod or private container network.

## CPU-only development

Most protocol, lifecycle, validation, and fault behavior does not require a
GPU:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/cpu.txt
PATH="$PWD/.venv/bin:$PATH" make check
```

On a Linux Docker host, run the official Triton container against a
deterministic fake SGLang server:

```bash
PATH="$PWD/.venv/bin:$PATH" make test-triton-cpu
```

That suite injects connection resets, timeouts, HTTP failures, corrupt
responses, downstream process replacement and outage, and Triton model
unload/load. It verifies both the expected failure and subsequent recovery.
The same suite can be run without a GPU or cloud credential.

See [Development and testing](docs/development.md) for the full test pyramid
and GPU test procedure.

## Validated matrix

The GPU path has been validated only with:

- one NVIDIA L40S 46 GB GPU;
- Triton Server 26.05 / 2.69.0;
- SGLang 0.5.14;
- Ubuntu 24.04 and Python 3.12;
- PyTorch 2.11.0+cu130 and apache-tvm-ffi 0.1.9; and
- `Qwen/Qwen3-0.6B` overridden to `Qwen3ForSequenceClassification` with three
  labels in the current sample configuration.

The public sample classification head is randomly initialized. It validates
serving mechanics, not ranking quality. The published 2026-07-12 GPU records
used the previous two-class configuration; rerun GPU validation after changing
the class count. A100, H100, H200, B-series,
multi-GPU, tensor parallelism, larger Qwen models, and private checkpoints have
not been validated.

Host-specific results are informational, not performance guarantees. In the
historical AWS L40S two-class run, the 300-item C8 binary path reached 40,414
documents/s versus 3,175 documents/s through SGLang's native nested-JSON scoring request.
See [benchmark records](docs/benchmarks/README.md) for methodology, latency, throughput,
and known variance.

## Repository map

| Path | Purpose |
| --- | --- |
| `deploy/common/` | Shared SGLang shim and Triton proxy model |
| `deploy/two_container/` | Recommended two-container Compose deployment |
| `deploy/single_container/` | Supervised one-container deployment |
| `deploy/python_model_managed/` | Separate lifecycle controller and request proxies |
| `deploy/python_model_managed_single_model/` | One model owning SGLang and inference |
| `model_repository/` | Workload adapter for the integrated backend |
| `rpc_transport/` | Instrumented binary protocol implementation |
| `rpc_model_repository/` | Triton proxy using the instrumented transport |
| `tests/unit/` | CPU-only contracts and failure-state tests |
| `tests/integration/` | Fake downstream and real-Triton CPU probes |
| `tests/functional/`, `tests/fault/`, `tests/lifecycle/` | GPU integration suites |
| `diagnostics/` | Triton/SGLang import and teardown investigations |
| `docs/benchmarks/` | Immutable host-specific benchmark reports |

## Documentation

- [Architecture and lifecycle](docs/architecture.md)
- [Deployment options](deploy/README.md)
- [Development and testing](docs/development.md)
- [Operations](OPERATIONS.md)
- [Backend isolation study](BACKEND_STUDY.md)
- [AWS G6e reproduction](docs/aws-g6e-reproduction.md)
- [Public release checklist](docs/release-checklist.md)
- [Class-score contract and migration](docs/class-score-contract.md)

## Project policy

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Report
security issues through the private process in [SECURITY.md](SECURITY.md), not
a public issue.

Known limitations include lack of scoring-request cancellation propagation,
the need for representative warmup after cold load, and the absence of a
production-duration RSS soak for the target checkpoint and traffic shape.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
