# AWS G6e memfd vs binary RPC item-count sweep — 2026-07-12

This is an informational steady-state measurement from one EC2 host. It is
not a CI threshold or a performance guarantee.

## Method

- EC2 instance: `g6e.2xlarge`
- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 595.71.05
- Model: `Qwen/Qwen3-0.6B`, sequence classification with two labels
- Embeddings: BF16 bits, width 1,024
- Items per request: 10, 50, 100, 200, 300, and 500
- Concurrency: 1, 2, 4, and 8
- Sample: ten warmups followed by 100 measured requests per case
- Order: ascending item count, then concurrency 1, 2, 4, and 8

Only one deployment owned the GPU at a time. The binary RPC Compose deployment
was measured first, stopped, and replaced by the combined memfd container. The
binary RPC Compose deployment was restored and verified with a real inference
after collection.

Both measured sweeps were warm. A clean memfd deployment whose first inference
used only ten items exceeded the client's 60-second timeout. After one 300-item
prime request, ten-item requests completed normally. A newly restored binary
RPC deployment also took 27.9 seconds for its first 300-item request. Readiness
therefore needs an inference warmup; HTTP health alone is not a sufficient
traffic-ready signal.

## Results

`Mean delta` is binary RPC mean divided by memfd mean. Positive means binary
RPC was slower. `Throughput delta` is binary RPC throughput divided by memfd
throughput. Positive means binary RPC was faster.

| Items | C | memfd mean | RPC mean | Mean delta | memfd p99 | RPC p99 | memfd items/s | RPC items/s | Throughput delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 20.87 ms | 21.03 ms | +0.7% | 21.22 ms | 21.54 ms | 478 | 475 | -0.7% |
| 10 | 2 | 41.12 ms | 40.74 ms | -0.9% | 133.69 ms | 129.98 ms | 486 | 490 | +0.9% |
| 10 | 4 | 40.94 ms | 41.30 ms | +0.9% | 42.60 ms | 81.17 ms | 974 | 947 | -2.7% |
| 10 | 8 | 44.79 ms | 82.77 ms | +84.8% | 48.33 ms | 105.07 ms | 1,709 | 919 | -46.2% |
| 50 | 1 | 21.43 ms | 21.41 ms | -0.1% | 22.38 ms | 21.80 ms | 2,329 | 2,331 | +0.1% |
| 50 | 2 | 40.06 ms | 39.88 ms | -0.4% | 41.90 ms | 44.59 ms | 2,492 | 2,502 | +0.4% |
| 50 | 4 | 42.13 ms | 42.49 ms | +0.9% | 44.68 ms | 46.68 ms | 4,733 | 4,691 | -0.9% |
| 50 | 8 | 45.99 ms | 85.76 ms | +86.5% | 48.95 ms | 106.33 ms | 8,331 | 4,605 | -44.7% |
| 100 | 1 | 22.12 ms | 22.32 ms | +0.9% | 22.56 ms | 24.38 ms | 4,512 | 4,470 | -0.9% |
| 100 | 2 | 41.45 ms | 41.17 ms | -0.7% | 45.95 ms | 43.88 ms | 4,793 | 4,850 | +1.2% |
| 100 | 4 | 44.18 ms | 44.38 ms | +0.4% | 47.85 ms | 47.60 ms | 9,024 | 8,984 | -0.4% |
| 100 | 8 | 50.97 ms | 88.08 ms | +72.8% | 57.45 ms | 110.01 ms | 12,126 | 9,029 | -25.5% |
| 200 | 1 | 23.24 ms | 23.42 ms | +0.8% | 24.28 ms | 26.52 ms | 8,585 | 8,523 | -0.7% |
| 200 | 2 | 43.65 ms | 42.90 ms | -1.7% | 45.90 ms | 45.53 ms | 9,149 | 9,309 | +1.7% |
| 200 | 4 | 60.41 ms | 47.69 ms | -21.1% | 67.11 ms | 52.82 ms | 13,164 | 16,711 | +26.9% |
| 200 | 8 | 55.91 ms | 55.83 ms | -0.1% | 62.34 ms | 61.99 ms | 27,374 | 27,540 | +0.6% |
| 300 | 1 | 33.03 ms | 25.87 ms | -21.7% | 229.62 ms | 29.82 ms | 9,067 | 11,569 | +27.6% |
| 300 | 2 | 46.74 ms | 46.61 ms | -0.3% | 49.11 ms | 48.27 ms | 12,815 | 12,849 | +0.3% |
| 300 | 4 | 54.75 ms | 51.39 ms | -6.1% | 250.37 ms | 54.99 ms | 21,849 | 23,262 | +6.5% |
| 300 | 8 | 62.61 ms | 64.95 ms | +3.7% | 262.17 ms | 79.76 ms | 37,911 | 35,791 | -5.6% |
| 500 | 1 | 27.81 ms | 29.02 ms | +4.4% | 28.58 ms | 29.71 ms | 17,936 | 17,189 | -4.2% |
| 500 | 2 | 49.68 ms | 57.09 ms | +14.9% | 51.86 ms | 369.08 ms | 20,093 | 17,486 | -13.0% |
| 500 | 4 | 56.11 ms | 57.76 ms | +2.9% | 66.06 ms | 63.31 ms | 35,497 | 34,476 | -2.9% |
| 500 | 8 | 85.62 ms | 111.60 ms | +30.3% | 104.46 ms | 392.83 ms | 45,503 | 35,375 | -22.3% |

## Interpretation

At concurrency one and two, the two transports generally had the same mean
latency. Most cases through concurrency four were also close. This supports the
earlier 300-item result that contiguous BF16 binary RPC has little steady-state
transport cost relative to memfd when requests are not highly concurrent.

At concurrency eight, memfd was materially better for 10, 50, and 100 items in
this original run. A follow-up direct-RPC benchmark reproduced the regression
without Triton and timing instrumentation isolated approximately 38 ms in the
small HTTP response-body read. The cause was the Nagle/delayed-ACK interaction
in `BaseHTTPRequestHandler`, not Triton proxy scheduling. Enabling
`TCP_NODELAY` reduced the Triton-path C8 mean from 84.52 to 45.88 ms for ten
items and from 93.71 to 51.53 ms for 100 items. See
`aws-g6e-rpc-c8-diagnostic-2026-07-12.md` for the controlled before/after data.

Several isolated tails occurred in both deployments, including memfd at 300
items and binary RPC at 500 items. With only one 100-request trial per cell,
p99 represents approximately one request and should not be treated as a stable
SLO estimate. Repeated, interleaved trials are required before making a
production tail-latency decision.

One-second GPU samples were similar: binary RPC averaged 20.2% SM utilization
with a 61% maximum, while memfd averaged 19.2% with a 66% maximum. The samples
cover different item/concurrency regimes and are diagnostics, not a
transport-only utilization comparison.

Raw results and GPU samples are stored under
`artifacts/aws-item-sweep-binary-2026-07-12/` and
`artifacts/aws-item-sweep-memfd-2026-07-12/`.
