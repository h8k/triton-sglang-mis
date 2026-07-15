# AWS G6e Python-model-managed validation — 2026-07-15

This is an informational validation from one EC2 host. It is not a CI
threshold or a performance guarantee. Only the experimental
`deploy/python_model_managed/` topology was measured; this run does not compare
it with the separate-container or `sglang_backend` paths.

> Historical baseline: this report covers the initial implementation in which
> one Python model instance combined lifecycle ownership and the inference data
> path. The current deployment separates the single lifecycle controller from
> eight request proxy instances; see the
> [managed runtime and proxy-pool report](aws-g6e-python-model-managed-proxy-pool-2026-07-15.md)
> for the newer result.

## Deployment and environment

```text
Triton Server 2.69.0
  -> stock Triton Python stub
     -> one CPU model instance
        -> managed SGLang shim process
           -> scheduler and detokenizer
              -> one L40S GPU
```

- EC2 instance family: G6e
- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 595.71.05
- Host: Ubuntu 24.04, Linux 6.17.0-1019-aws
- Docker: 29.6.1; Compose: 5.3.1
- Triton: 26.05 / 2.69.0
- SGLang: 0.5.14
- Model: `Qwen/Qwen3-0.6B`, overridden to
  `Qwen3ForSequenceClassification` with three labels
- Managed image ID:
  `sha256:99b200e8b442ba7a5bc63472667866829b314aec89a06dcbea59036ba24e18d3`
- Managed image size: 12,754,094,461 bytes

The first container start compiled TVM-FFI and FlashInfer kernels during the
mandatory 300-item warmup. Triton did not report the model ready until that
warmup completed.

## Functional and lifecycle validation

The initial three-request smoke test returned score shape `[300, 3]`, score sum
`300.0`, and prompt-token count `611`.

Ten measured load/infer/unload cycles then completed without an inference
failure. Every load was followed by a real 300-item request. Every unload
waited for the shim to disappear before recording resource state.

| Measurement | Result |
| --- | ---: |
| Successful cycles | 10 / 10 |
| Mean unload time | 4.955 s |
| Mean reload and warmup time | 23.592 s |
| Shim PIDs after every unload | 0 |
| GPU memory after every unload | 490 MiB |

The remaining 490 MiB belonged to Triton Server's CUDA context. No SGLang
process remained after unload.

The first implementation sent `SIGTERM` to the entire SGLang process group.
GPU testing showed that this could terminate the scheduler before
`Engine.shutdown()` and produce a false child-crash report during normal
unload. The final implementation sends graceful `SIGTERM` only to the shim,
lets `Engine.shutdown()` order child teardown, and reserves process-group
`SIGKILL` for the bounded timeout path. The ten-cycle result above was
collected after that correction.

PyTorch emitted `destroy_process_group() was not called before program exit`
on graceful SGLang teardown. It did not correspond to a live process, retained
GPU allocation, non-zero exit, or segfault in this run.

## Scheduler fault containment

The scheduler was killed with `SIGKILL` while the model was ready. The shim
detected the exact dead scheduler PID, exited, and the parent monitor requested
Triton model unload.

| Check | Result |
| --- | --- |
| Triton remained live | pass |
| Managed model became unavailable and unloaded | pass |
| Shim PIDs after failure | 0 |
| GPU memory after failure | 490 MiB (Triton only) |
| Explicit reload after failure | pass |
| Inference after reload | pass |

## Performance

Each case used ten warmups and 100 measured requests. A request contained ten
query tokens and 300 BF16 item embeddings of width 1,024. The binary embedding
payload was 614,400 bytes per request.

| Concurrency | Mean | p50 | p95 | p99 | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.31 ms | 24.27 ms | 24.57 ms | 24.73 ms | 12,313 items/s |
| 2 | 45.17 ms | 45.10 ms | 46.71 ms | 49.83 ms | 13,195 items/s |
| 4 | 90.79 ms | 91.99 ms | 93.89 ms | 94.09 ms | 12,996 items/s |
| 8 | 177.03 ms | 182.42 ms | 187.45 ms | 188.37 ms | 13,058 items/s |

Throughput saturated near 13,000 items/s while latency scaled nearly linearly
with concurrency. This is expected because the managed config deliberately
uses one synchronous Triton Python model instance to guarantee ownership of
exactly one SGLang process. The one-second GPU samples averaged 21.3% SM
utilization and peaked at 33%; samples include idle gaps between concurrency
cases.

## Triton shutdown and residue

After the benchmark, `docker stop --time 45` sent Triton `SIGTERM` while the
model was loaded.

| Check | Result |
| --- | --- |
| Stop duration | 10.308 s |
| Container exit code | 0 |
| OOM killed | false |
| Triton reported zero live models | pass |
| Segfault markers | 0 |
| Exit-timeout markers | 0 |
| Host GPU processes after stop | 0 |

Raw lifecycle CSV, per-concurrency JSON, GPU samples, fault logs, final
container log, and a redacted system snapshot are stored under
`artifacts/python-model-managed-gpu/` in the validation working copy.
