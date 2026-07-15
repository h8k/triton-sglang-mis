# AWS G6e binary RPC C8 diagnostic — 2026-07-12

This follow-up explains the small-item concurrency-eight regression recorded in
the item-count sweep. It was reproduced and fixed on the same
`g6e.2xlarge`/L40S host.

## Question

The original binary RPC result stopped scaling above concurrency four for 10,
50, and 100 items. The diagnostic separated two paths:

```text
direct: client -> SGLang binary HTTP server -> Engine.async_score()
proxy:  client -> Triton -> SGLang binary HTTP server -> Engine.async_score()
```

Each response also reported monotonic duration counters for:

- client request write;
- time waiting for HTTP response headers;
- response body read;
- server request read and binary decode;
- `adapter.execute()` plus `Engine.async_score()`;
- server response encoding; and
- total RPC and Triton proxy time.

The counters are durations, not wall-clock timestamps, so no cross-process
clock synchronization is required.

## Root cause

The direct path had the same regression as the Triton path, which ruled out the
Triton proxy. For 10, 50, and 100 items, `response.read()` consumed about 38 ms
after the response headers had already arrived. At 200 items it fell to about
0.6 ms.

The score body contains two FP32 values per item:

| Items | Response body |
| ---: | ---: |
| 10 | 80 bytes |
| 50 | 400 bytes |
| 100 | 800 bytes |
| 200 | 1,600 bytes |

The discontinuity at approximately one Ethernet MSS identifies the classic
Nagle algorithm plus TCP delayed-ACK interaction. `BaseHTTPRequestHandler`
wrote the headers and small body separately on a socket without `TCP_NODELAY`.
The fix sets `disable_nagle_algorithm = True` on the binary score handler.

## Before and after

All rows use concurrency eight, ten warmups, and 100 measured requests. Request
throughput is shown because it is comparable across item counts.

### Direct SGLang binary server

| Items | Mean before | Mean after | p99 before | p99 after | req/s before | req/s after | Body read before | Body read after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 87.83 ms | 43.76 ms | 137.02 ms | 51.15 ms | 87.5 | 175.5 | 37.71 ms | 0.44 ms |
| 50 | 81.89 ms | 44.85 ms | 95.56 ms | 51.98 ms | 93.6 | 171.1 | 37.63 ms | 0.48 ms |
| 100 | 83.50 ms | 48.49 ms | 89.75 ms | 54.89 ms | 91.8 | 158.1 | 37.67 ms | 0.53 ms |
| 200 | 52.62 ms | 53.19 ms | 61.49 ms | 59.79 ms | 146.4 | 145.2 | 0.61 ms | 0.60 ms |

### Triton proxy path

| Items | Mean before | Mean after | p99 before | p99 after | req/s before | req/s after | Body read before | Body read after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 84.52 ms | 45.88 ms | 104.50 ms | 49.96 ms | 93.7 | 166.8 | 38.29 ms | 0.58 ms |
| 50 | 87.30 ms | 47.59 ms | 109.17 ms | 53.03 ms | 89.6 | 161.0 | 38.29 ms | 0.44 ms |
| 100 | 93.71 ms | 51.53 ms | 117.12 ms | 56.54 ms | 82.3 | 148.7 | 38.28 ms | 0.63 ms |
| 200 | 57.19 ms | 56.51 ms | 63.04 ms | 61.98 ms | 134.2 | 135.6 | 0.62 ms | 0.54 ms |

After the fix, Triton added approximately 2-3 ms of end-to-end mean latency for
10 through 100 items relative to a direct call. Its internal proxy work outside
the measured RPC was about 0.1 ms; the rest is the ordinary client-to-Triton
request path and scheduling.

The 300- and 500-item trials still showed run-to-run SGLang scheduling and tail
variance, but their response bodies were already above one MSS and did not
exhibit the 38 ms body-read delay. They are unrelated to the small-response TCP
bug.

## Reproduction

The Compose file exposes the direct diagnostic endpoint on loopback only.

```bash
docker compose -f compose.rpc.yml up -d
curl --fail http://localhost:19000/health
curl --fail http://localhost:18000/v2/models/sglang_mis_rpc/ready

PATH=/path/to/venv/bin:$PATH \
PYTHONPATH="$PWD" \
RESULT_DIR="$PWD/artifacts/rpc-diagnostic" \
BENCHMARK_CONCURRENCY=8 \
bash ci/run_rpc_diagnostic.sh
```

Raw pre-fix and post-fix results are stored under
`artifacts/aws-rpc-diagnostic-c8-before-2026-07-12/` and
`artifacts/aws-rpc-diagnostic-c8-nodelay-2026-07-12/`.

## Follow-up optimization experiments

After fixing the 38 ms delayed-ACK stall, three smaller optimizations were
tested without changing the two-container deployment:

1. use Triton's official gRPC ingress instead of HTTP;
2. set `TCP_NODELAY` on the internal RPC client as well as the server; and
3. read successful score responses directly into their final NumPy output
   buffer instead of creating an intermediate `bytes` object and copying it.

The gRPC comparison was repeated with the protocol order reversed. At the small
item counts where ingress overhead matters most, neither protocol had a
repeatable advantage:

| Items | Trial | HTTP mean | gRPC mean | HTTP throughput | gRPC throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | HTTP first | 45.36 ms | 45.13 ms | 1,688 items/s | 1,699 items/s |
| 10 | gRPC first | 45.90 ms | 46.03 ms | 1,669 items/s | 1,665 items/s |
| 50 | HTTP first | 47.36 ms | 47.20 ms | 8,079 items/s | 8,120 items/s |
| 50 | gRPC first | 48.34 ms | 48.33 ms | 7,910 items/s | 7,939 items/s |
| 100 | HTTP first | 50.58 ms | 51.12 ms | 15,147 items/s | 14,984 items/s |
| 100 | gRPC first | 51.27 ms | 51.63 ms | 14,945 items/s | 14,838 items/s |

At 200 through 500 items, isolated engine and tail events moved between the
first and second protocol in the sequence. The reported `server_engine` time
moved with the end-to-end result, so those differences were SGLang scheduling
variance rather than ingress protocol cost.

Client-side `TCP_NODELAY` and direct response-buffer reads reduced the already
sub-millisecond response-read stage by at most about 0.2 ms and did not produce
a repeatable throughput change. They added connection and buffer-management
code, so both experiments were discarded. Finite-embedding validation was not
disabled: server read, decode, and validation were already below 0.5 ms in the
Triton-path small-item trials, which did not justify removing the safety check.

The latency budget explains the result. In the optimized experiment's ten-item
C8 HTTP trial, the 45.36 ms end-to-end mean contained 42.25 ms in the SGLang
engine. The entire Triton ingress, proxy, internal binary transport, decode, and
response path therefore contributed only about 3.1 ms. After the server-side
`TCP_NODELAY` fix, further transport work has a low single-digit percentage
ceiling; the next material optimization would have to change SGLang model
execution or batching, not the deployment boundary.

The rejected-experiment artifacts are stored locally under
`artifacts/aws-triton-ingress-optimized-2026-07-12/` and
`artifacts/aws-triton-ingress-reverse-2026-07-12/`. They are intentionally not
part of the production code path.
