# AWS G6e production item-distribution benchmark — 2026-07-12

This is an informational steady-state measurement from one EC2 host. It is not
a CI threshold or a production SLO.

## Method

- Host: the tuned `g6e.2xlarge` / NVIDIA L40S environment documented in
  `docs/aws-g6e-reproduction.md`
- Path: client to Triton HTTP to contiguous BF16 binary RPC to SGLang
- Item width: 1,024 BF16 values
- Item-count distribution: min 2, P25 50, P50 150, P75 200, P99 350, max 500
- Distribution construction: deterministic piecewise-linear inverse CDF,
  stratified into 1,000 points and shuffled with seed 1,234
- Actual distribution: min 2, P25 50, P50 150, P75 200, P99 350.15, max 500,
  mean 145.634 items per request
- Concurrency: 1, 2, 4, and 8
- Sample: 50 warmups followed by 1,000 measured requests per concurrency
- Inputs: every request was allocated and converted to BF16 before the timed
  interval
- Load model: closed-loop clients; each worker starts its next request after
  the previous response completes

Each concurrency used the exact same shuffled item-count sequence. One run
contains 145,634 documents and 298,258,432 embedding bytes. The runner captured
a full system snapshot with the raw artifacts.

## Results

| Concurrency | Mean latency | P50 | P95 | P99 | Requests/s | Documents/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 22.52 ms | 22.38 ms | 25.09 ms | 26.14 ms | 44.29 | 6,451 |
| 2 | 38.09 ms | 37.94 ms | 39.95 ms | 41.54 ms | 52.40 | 7,631 |
| 4 | 42.21 ms | 41.06 ms | 43.92 ms | 45.62 ms | 94.51 | 13,764 |
| 8 | 49.50 ms | 47.13 ms | 53.77 ms | 58.04 ms | 160.91 | 23,434 |
| 8 repeat | 47.27 ms | 46.96 ms | 53.03 ms | 55.21 ms | 168.75 | 24,575 |

Concurrency eight delivered the highest measured throughput. Across its two
runs, the range was 160.91-168.75 requests/s and 23,434-24,575 documents/s;
mean latency was 47.27-49.50 ms and p99 was 55.21-58.04 ms.

## Latency by request size

The following is the stable concurrency-eight repeat. The `351+` bucket
contains the upper one percent of requests and includes the 500-document max.

| Documents | Requests | Mean documents | Mean latency | P50 | P95 | P99 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-50 | 251 | 26.02 | 46.27 ms | 45.80 ms | 51.75 ms | 54.33 ms |
| 51-150 | 251 | 100.60 | 46.66 ms | 46.20 ms | 52.25 ms | 55.25 ms |
| 151-200 | 249 | 175.40 | 47.54 ms | 47.46 ms | 52.79 ms | 54.83 ms |
| 201-350 | 239 | 275.54 | 48.58 ms | 48.23 ms | 53.66 ms | 55.09 ms |
| 351-500 | 10 | 432.50 | 49.90 ms | 49.72 ms | 53.47 ms | 53.49 ms |

The C8 median increased by only 3.92 ms from the smallest bucket to the largest
bucket. At C1 the same endpoints were 20.85 and 26.70 ms. Scheduling and fixed
per-request work therefore dominate the item-count slope at higher concurrency.

## RPC timing and tail observation

In the stable C8 repeat, mean RPC time was 43.49 ms. Its main components were:

| Stage | Mean | P99 |
| --- | ---: | ---: |
| Request write | 0.24 ms | 0.81 ms |
| Server read/decode | 0.29 ms | 1.41 ms |
| SGLang engine | 41.87 ms | 49.34 ms |
| Server encode | 0.01 ms | 0.03 ms |
| Response read | 0.52 ms | 2.31 ms |

The first C8 run contained a sub-one-percent transient with a 337.77 ms maximum;
334.77 ms was attributed to the SGLang engine rather than network write/read or
binary serialization. The immediate 1,000-request C8 repeat had zero requests
over 100 ms and a 57.76 ms maximum. This makes the first event a transient
engine/scheduler stall, but more repeated and interleaved trials are required
before defining a tail-latency SLO.

No RPC retries occurred. Triton and SGLang were healthy after the measurement.
Raw JSON, CSV, and system settings are stored under
`artifacts/aws-mixed-items-2026-07-12/` on the measurement workspace.

## Reproduce

```bash
PATH="$HOME/sglang/bench-venv/bin:$PATH" \
PYTHON_BIN="$HOME/sglang/bench-venv/bin/python" \
RESULT_DIR="$PWD/artifacts/aws-mixed-items" \
bash ci/run_mixed_items_benchmark.sh
```

Override `ITEM_QUANTILES`, `BENCHMARK_REQUESTS`, `BENCHMARK_WARMUPS`, or
`BENCHMARK_CONCURRENCIES` to test another traffic model.
