# AWS G6e Triton → native SGLang score API benchmark — 2026-07-12

This is an informational measurement from one EC2 host. It is not a CI
threshold or a performance guarantee.

## Architecture

```text
Triton HTTP client
  -> Triton 2.69 Python backend (8 CPU instances, no GPU device)
  -> SGLang v0.5.14 native POST /v1/score
  -> Qwen3ForSequenceClassification on one L40S
```

There is no custom server inside the SGLang container. Compose runs the
official `lmsysorg/sglang:v0.5.14` image with `--enable-mis`. The only custom
adapter is the Triton Python model, which maps the Triton tensor contract to
SGLang's native scoring request.

## Environment

- EC2 instance: `g6e.2xlarge`
- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 595.71.05
- SGLang image: `lmsysorg/sglang:v0.5.14`
- SGLang image digest:
  `sha256:5027e95bf6ec536856b1b52a91d1f35ff5c564ab83e8a94758a169ff09bb8df3`
- Triton image: `nvcr.io/nvidia/tritonserver:26.05-py3`
- Model: `Qwen/Qwen3-0.6B`, overridden to
  `Qwen3ForSequenceClassification`, two labels
- Input: ten query tokens and 300 BF16 item embeddings of width 1,024
- Sample: ten warmups and 100 measured requests per concurrency

Triton had no Docker GPU device request and loaded eight `KIND_CPU` Python
instances. SGLang alone owned the GPU.

## Results

| Concurrency | Mean | p50 | p95 | p99 | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 274.00 ms | 272.94 ms | 282.07 ms | 289.49 ms | 1,095 items/s |
| 2 | 322.48 ms | 317.86 ms | 338.28 ms | 464.54 ms | 1,846 items/s |
| 4 | 391.71 ms | 390.93 ms | 493.39 ms | 506.36 ms | 3,021 items/s |
| 8 | 727.79 ms | 713.33 ms | 959.87 ms | 1,010.53 ms | 3,175 items/s |

The same model contract's earlier isolated-worker/memfd observation on a
different L40S host was 11,087, 13,368, 25,296, and 38,529 items/s. The native
HTTP score path was therefore about 7.2–12.1 times slower in this cross-host
comparison.

## Why the native endpoint is expensive for this input

The Triton client sends 614,400 bytes of BF16 embedding data per request.
SGLang's native `ScoringRequest.item_embed_overrides` schema is a nested JSON
float array, so the adapter must expand BF16 to FP32 and serialize every value.
For the seeded benchmark request:

- BF16 tensor: 614,400 bytes
- FP32 tensor before JSON: 1,228,800 bytes
- compact JSON request: 5,089,480 bytes
- JSON/BF16 expansion: 8.28x

During the full run, one-second `nvidia-smi dmon` samples showed average SM
utilization of 3.7% and a maximum of 15%. Memory-controller utilization averaged
1.0% and peaked at 3%. This indicates that Python conversion, JSON
serialization/parsing, allocation, and copying dominate this workload rather
than GPU scoring.

This does not mean process isolation intrinsically costs 7–12x. It measures the
official JSON scoring contract for large embedding overrides. A binary RPC or
shared-memory transport can retain process/container isolation without this
JSON expansion.

## Historical reproduction note

`compose.rpc.yml` now uses the binary transport documented in
`aws-g6e-binary-rpc-2026-07-12.md`. This page records the earlier native JSON
API baseline; switching the current Compose file back to `/v1/score` is
required to reproduce it exactly.

The raw JSON, CSV, GPU samples, and service logs from this run are under
`artifacts/aws-rpc-2026-07-12/` in the working copy.
