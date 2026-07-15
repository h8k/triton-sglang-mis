# AWS G6e managed runtime and proxy-pool validation — 2026-07-15

This is an informational validation from one EC2 host, not a CI threshold or
performance guarantee. It validates the experimental
`deploy/python_model_managed/` topology after separating lifecycle ownership
from the inference data path.

## Deployment and environment

```text
Triton Server 2.69.0
  ├─ sglang_runtime: one CPU controller instance
  │    └─ one isolated SGLang shim
  │         ├─ scheduler
  │         └─ detokenizer
  └─ sglang_mis_rpc: eight CPU proxy instances
       └─ direct binary HTTP to the same SGLang shim
```

- EC2 instance family: G6e
- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 595.71.05
- Docker: 29.6.1; Compose: 5.3.1
- Triton: 26.05 / 2.69.0
- SGLang: 0.5.14
- Model: `Qwen/Qwen3-0.6B`, overridden to
  `Qwen3ForSequenceClassification` with three labels
- Final image ID:
  `sha256:3d08435c03237ae173b5eac5330a8ed41a056f8705fce01f87ba8e7cbce8c40f`
- Final image size: 12,754,095,423 bytes

The observed process tree contained exactly one controller stub, eight proxy
stubs, one shim, one scheduler, and one detokenizer. A smoke request returned
score shape `[300, 3]`, score sum `300.0`, and prompt-token count `611`.

## Repeated lifecycle validation

Ten unload/load cycles used the dependency order below. Every reload included
a real 300-item inference request.

```text
unload sglang_mis_rpc -> unload sglang_runtime
load sglang_runtime -> wait ready -> load sglang_mis_rpc
```

| Measurement | Result |
| --- | ---: |
| Successful cycles and inferences | 10 / 10 |
| Mean unload time | 3.459 s |
| Mean reload and warmup time | 25.522 s |
| Shim PIDs immediately after every unload | 0 |
| GPU memory after settled unload | 490 MiB |

Nine immediate post-unload GPU samples were already at 490 MiB. One sample was
12,782 MiB just after the shim PID disappeared because the driver release had
not settled; the next unload sample was 490 MiB. The remaining 490 MiB belonged
to Triton Server's CUDA context. No SGLang process remained.

## Scheduler fault containment

The scheduler was killed with `SIGKILL` while both models were ready. The shim
detected its dead child and exited. The controller requested proxy unload,
waited until all eight proxy Python stubs had actually exited, and only then
unloaded itself. Triton logged proxy unload completion at `11:56:52` and
controller completion at `11:56:55`.

| Check | Result |
| --- | --- |
| Triton remained live | pass |
| Both models became unavailable | pass |
| Proxy completed unload before controller | pass |
| Shim PIDs after failure | 0 |
| GPU memory after failure | 490 MiB |
| Explicit reload and concurrency-eight inference | pass |

## Performance

Each case used ten warmups and 100 measured requests on the final image. A
request contained ten query tokens and 300 BF16 item embeddings of width
1,024, for a 614,400-byte embedding payload.

| Concurrency | Mean | p50 | p95 | p99 | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.62 ms | 24.54 ms | 25.29 ms | 25.70 ms | 12,160 items/s |
| 2 | 38.98 ms | 38.93 ms | 39.54 ms | 39.86 ms | 15,288 items/s |
| 4 | 43.98 ms | 43.43 ms | 47.15 ms | 54.69 ms | 27,031 items/s |
| 8 | 56.90 ms | 56.24 ms | 72.45 ms | 79.99 ms | 40,520 items/s |

The initial combined controller/data-path implementation saturated near
13,000 items/s. Keeping one lifecycle owner while moving inference to eight
independent proxies restored scaling to about 40,500 items/s at concurrency
eight. One-second GPU samples averaged 20.3% SM utilization and peaked at 46%;
the samples include idle gaps between cases.

## Triton SIGTERM and residue

After a post-fault reload and successful inference, `docker stop --time 45`
sent Triton `SIGTERM` while both models were loaded.

| Check | Result |
| --- | --- |
| Stop duration | 11.591 s |
| Container exit code | 0 |
| OOM killed | false |
| Triton reported zero live models | pass |
| Segfault markers | 0 |
| Exit-timeout markers | 0 |
| Host GPU processes after stop | 0 |

PyTorch emitted its existing `destroy_process_group() was not called before
program exit` warning during graceful SGLang teardown. It did not correspond
to a live process, retained GPU allocation, non-zero exit, or segfault.

Raw lifecycle CSV, smoke outputs, process tree, fault logs, benchmark JSON,
GPU samples, and final container logs are stored under
`artifacts/python-model-managed-pool-gpu/` in the validation working copy.
