# AWS G6e Triton → SGLang binary RPC benchmark — 2026-07-12

This is an informational measurement from one EC2 host. It is not a CI
threshold or a performance guarantee.

## Deployment

```text
Triton HTTP client
  -> official Triton 2.69 image
     -> mounted CPU-only Python model
     -> 614,480-byte binary HTTP request
  -> official SGLang v0.5.14 image
     -> mounted binary score shim
     -> Engine.async_score()
  -> L40S GPU
```

Both containers use official images pinned by digest. There is no application
image build. The Compose file mounts the Triton model repository, transport
module, SGLang adapter, and engine configuration read-only. This maps directly
to Kubernetes ConfigMap or read-only image-layer deployment.

## Environment

- EC2 instance: `g6e.2xlarge`
- GPU: NVIDIA L40S, 46,068 MiB
- Driver: 595.71.05
- SGLang image digest:
  `sha256:5027e95bf6ec536856b1b52a91d1f35ff5c564ab83e8a94758a169ff09bb8df3`
- Triton image digest:
  `sha256:f319b4364ab48ab44c846654c4aca8ed1e1c6c1687a7c510d1c58b524ca84cdc`
- Model: `Qwen/Qwen3-0.6B`, overridden to
  `Qwen3ForSequenceClassification`, two labels
- Request: ten query tokens and 300 BF16 item embeddings of width 1,024
- Wire body: 80 bytes of INT64 query IDs plus 614,400 bytes of BF16 data
- Sample: ten warmups and 100 measured requests per concurrency

Triton had no Docker GPU device request. Only SGLang owned the GPU.

## Results

| Concurrency | Mean | p50 | p95 | p99 | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.40 ms | 25.31 ms | 25.64 ms | 28.16 ms | 11,786 items/s |
| 2 | 48.00 ms | 46.12 ms | 46.72 ms | 137.27 ms | 12,476 items/s |
| 4 | 51.23 ms | 50.89 ms | 53.79 ms | 57.75 ms | 23,346 items/s |
| 8 | 57.12 ms | 56.51 ms | 68.39 ms | 74.50 ms | 40,414 items/s |

No inference or transport errors occurred. At concurrency two, one connection
setup/scheduling outlier affected p99 but not p95.

## Same-host memfd comparison

The original combined Triton/SGLang memfd image was rebuilt and measured on
this same EC2 instance. The binary RPC Compose stack was stopped during the
memfd run so that both deployments had exclusive use of the same L40S. Both
runs used the same client, model, input, ten warmups, 100 measured requests,
and concurrency order.

| Concurrency | memfd mean / p95 / p99 | Binary mean / p95 / p99 | memfd throughput | Binary throughput | Binary delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.17 / 29.96 / 33.43 ms | 25.40 / 25.64 / 28.16 ms | 11,886 items/s | 11,786 items/s | -0.8% |
| 2 | 48.01 / 47.58 / 139.60 ms | 48.00 / 46.72 / 137.27 ms | 12,476 items/s | 12,476 items/s | +0.0% |
| 4 | 51.60 / 53.47 / 58.56 ms | 51.23 / 53.79 / 57.75 ms | 23,179 items/s | 23,346 items/s | +0.7% |
| 8 | 64.86 / 80.66 / 261.16 ms | 57.12 / 68.39 / 74.50 ms | 35,731 items/s | 40,414 items/s | +13.1% |

At concurrency one through four, throughput differed by no more than 0.8%.
The concurrency-eight memfd sample had a large tail event: its median was
52.84 ms, but p99 reached 261.16 ms. This single 100-request run is enough to
show that binary RPC does not introduce a large steady-state penalty, but it
is not enough to claim that binary RPC intrinsically has better tail latency.
That would require repeated, interleaved trials and confidence intervals.

The memfd run's one-second GPU samples showed 19.9% average and 40% maximum SM
utilization. The binary run showed 22.8% average and 60% maximum. Each run only
produced 12 samples, so these values are supporting diagnostics rather than a
precise utilization comparison.

For historical context, the earlier RunPod memfd result was 11,087, 13,368,
25,296, and 38,529 items/s at concurrency 1, 2, 4, and 8. The native JSON API
on this AWS host achieved only 1,095, 1,846, 3,021, and 3,175 items/s. The
binary body avoids the Python-float and JSON expansion that starved the GPU in
that deployment.

The memfd image was built from the repository's `deploy/Dockerfile` on top of
Triton 26.05 and installed SGLang 0.5.14 into an isolated worker environment.
Its final local image ID was
`sha256:cdb466f4b97d34f3f63bbeecc5b9f9670ae738e42b3bbdc071f26e271b744c33`.

## Serialization behavior

The request body is sent as two contiguous memoryviews: INT64 query IDs and raw
BF16 bits. The SGLang shim validates the dimensions from bounded headers and
uses `numpy.frombuffer()` to create views. It does not create one Python float
object per embedding value.

| Representation | Bytes per request |
| --- | ---: |
| BF16 tensor | 614,400 |
| Binary request body including query | 614,480 |
| Native compact JSON request | 5,089,480 |

The response is only 2,400 bytes of FP32 scores plus small headers.

## Reproduction

```bash
docker compose -f compose.rpc.yml up -d
curl --fail localhost:18000/v2/models/sglang_mis_rpc/ready
PATH=/path/to/client-venv/bin:$PATH \
  RESULT_DIR="$PWD/artifacts/binary-rpc-benchmark" \
  bash ci/run_rpc_benchmark.sh
```

Raw results, GPU samples, and service logs are under
`artifacts/aws-binary-rpc-2026-07-12/` and
`artifacts/aws-memfd-2026-07-12/` in the working copy. After the memfd
measurement, the combined container was removed and the two-container binary
RPC Compose deployment was restored and verified ready.
