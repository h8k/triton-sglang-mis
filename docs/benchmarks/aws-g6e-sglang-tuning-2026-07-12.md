# AWS G6e SGLang MIS parameter tuning — 2026-07-12

This experiment tunes SGLang 0.5.14 without changing the two-container Triton
and SGLang deployment or the binary RPC protocol.

## Constraints from the MIS implementation

Multi-item scoring is a prefill-only path. SGLang 0.5.14 enforces several
settings when `enable_mis=true`:

- the prefill and decode attention backends must both be `flashinfer`;
- CUDA graph is disabled;
- radix cache is disabled; and
- chunked prefill is disabled.

Those options are therefore not useful tuning axes for this workload. The
tested settings were static memory fraction, maximum running requests, maximum
prefill tokens, overlap scheduling, and experimental full-model
`torch.compile`.

## Method

- EC2 `g6e.2xlarge`, one NVIDIA L40S
- `Qwen/Qwen3-0.6B` sequence classification, BF16
- direct binary calls to the SGLang service for engine isolation
- 10, 100, 300, and 500 item embeddings per request
- concurrency eight, ten warmups, and 100 measured requests
- a clean SGLang restart and one 300-item prime request per configuration

The baseline was:

```json
{
  "mem_fraction_static": 0.45,
  "max_running_requests": 512,
  "max_prefill_tokens": 8192,
  "chunked_prefill_size": -1
}
```

## Screening results

These are the first controlled C8 trial for each configuration. The 500-item
column is tail-sensitive and was repeated for the final decision.

| Variant | 10 mean | 100 mean | 300 mean | 500 mean | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 43.46 ms | 48.55 ms | 54.37 ms | 109.24 ms | 21,687 MiB |
| `max_running_requests=16` | 43.46 ms | 46.90 ms | 57.73 ms | 88.43 ms | 21,239 MiB |
| `max_running_requests=64` | 42.70 ms | 45.00 ms | 54.50 ms | 85.60 ms | 21,251 MiB |
| `mem_fraction_static=0.25` | 43.43 ms | 46.87 ms | 55.02 ms | 88.90 ms | 12,363 MiB |
| `max_prefill_tokens=4096` | 43.84 ms | 46.25 ms | 72.04 ms | 78.44 ms | 21,321 MiB |
| `max_prefill_tokens=6144` | 42.88 ms | 47.85 ms | 54.56 ms | 92.50 ms | 21,321 MiB |
| Disable overlap scheduler | 41.53 ms | 43.27 ms | 56.02 ms | 76.74 ms | 21,321 MiB |
| Experimental `torch.compile` | 42.31 ms | 47.98 ms | 57.30 ms | 92.09 ms | 21,321 MiB |

Reducing `max_prefill_tokens` to 4,096 split the 300-item C8 workload and
regressed it by about 32%. The 6,144 compromise did not retain the 500-item
gain. `torch.compile` also had no consistent benefit. Lowering
`max_running_requests` reduced capacity without improving the final combined
candidate, so the 512-request limit was retained.

## Selected configuration

```json
{
  "mem_fraction_static": 0.25,
  "max_running_requests": 512,
  "max_prefill_tokens": 8192,
  "chunked_prefill_size": -1,
  "disable_overlap_schedule": true
}
```

MIS requests consist of one prefill forward and produce no decode loop. On this
path, disabling the normal CPU/GPU overlap scheduler removed scheduling and
handoff overhead rather than hiding useful decode work.

Three baseline and three candidate C8 trials were run. The table uses the
median value across the three trials for each reported statistic.

| Items | Baseline mean | Tuned mean | Mean delta | Baseline p99 | Tuned p99 | Baseline throughput | Tuned throughput | Throughput delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 42.58 ms | 40.55 ms | -4.8% | 47.83 ms | 46.42 ms | 1,800 items/s | 1,884 items/s | +4.6% |
| 100 | 48.06 ms | 43.48 ms | -9.5% | 54.64 ms | 50.52 ms | 16,031 items/s | 17,560 items/s | +9.5% |
| 300 | 57.26 ms | 56.79 ms | -0.8% | 69.75 ms | 71.15 ms | 40,458 items/s | 40,733 items/s | +0.7% |
| 500 | 106.98 ms | 81.21 ms | -24.1% | 387.34 ms | 108.45 ms | 36,591 items/s | 47,883 items/s | +30.9% |

The 500-item runs occasionally contained one roughly 300-400 ms tail request in
both configurations. The tuned median is better, but production p99 still
requires longer repeated trials.

The tuned configuration also improved single-concurrency latency and
throughput in the one recorded C1 trial:

| Items | Baseline mean | Tuned mean | Baseline throughput | Tuned throughput |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 19.92 ms | 19.54 ms | 501 items/s | 511 items/s |
| 100 | 21.30 ms | 20.45 ms | 4,686 items/s | 4,881 items/s |
| 300 | 22.95 ms | 22.05 ms | 13,046 items/s | 13,578 items/s |
| 500 | 24.91 ms | 23.74 ms | 20,036 items/s | 21,019 items/s |

Static GPU allocation fell from 21,687 MiB to 12,417 MiB, a reduction of 9,270
MiB. A maximum-contract smoke request with 8,192 item embeddings succeeded with
an output shape of `[8192, 2]` and 16,395 prompt tokens.

## Full Triton-path tuned result

The final configuration was also measured through
`client -> Triton -> binary RPC -> SGLang`. Selected C8 results were:

| Items | Mean | p99 | Throughput |
| ---: | ---: | ---: | ---: |
| 10 | 41.63 ms | 47.10 ms | 1,831 items/s |
| 50 | 41.36 ms | 51.39 ms | 9,210 items/s |
| 100 | 45.68 ms | 54.88 ms | 16,715 items/s |
| 200 | 51.03 ms | 64.13 ms | 29,981 items/s |
| 300 | 58.39 ms | 73.70 ms | 39,461 items/s |
| 500 | 86.38 ms | 113.54 ms | 45,162 items/s |

Raw direct-tuning data and the full 24-cell Triton-path sweep are stored under
`artifacts/aws-sglang-config-tuning-2026-07-12/` and
`artifacts/aws-sglang-tuned-triton-2026-07-12/`.
