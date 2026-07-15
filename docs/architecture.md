# Architecture and lifecycle

## Design goal

The service scores a variable number of precomputed item embeddings against
one tokenized query. The transport must preserve large BF16 tensors without
turning every value into a Python float or loading Triton and SGLang into the
same Python process.

Both supported topologies preserve this process boundary:

```text
external client
  -> Triton ingress
     -> CPU Python backend instance
        -> binary HTTP over private network or Pod loopback
           -> SGLang shim
              -> SGLang Engine and scheduler
                 -> GPU
```

The recommended two-container deployment places the processes in separate
containers. The single-container deployment places both process groups in one
Triton-derived image and connects them over container loopback. In neither
case does Triton's Python model execute or import SGLang.

## Ownership

| Component | Owns | Must not own |
| --- | --- | --- |
| Client | Triton tensor request | SGLang internal endpoint |
| Triton process | Public ingress, tensor validation, bounded RPC retry | SGLang runtime |
| SGLang process | Model, scheduler, engine health, GPU | Public Service ingress |
| Container supervisor or Kubernetes | Restart and readiness | Application-level score semantics |

Only SGLang uses the GPU. In the two-container option, only its container
requests the device. Triton instances each keep one persistent internal HTTP
connection; this avoids reconnect overhead while preserving a process
boundary.

## Why binary HTTP

A 300-by-1,024 BF16 tensor contains 614,400 bytes. SGLang's native scoring
schema represents embedding overrides as nested JSON floats, producing a
roughly 5 MiB request in the recorded workload. The binary contract sends
query IDs followed by contiguous BF16 bits and decodes both with NumPy views.

The protocol is intentionally small:

```text
request body  = little-endian INT64 query IDs || little-endian UINT16 BF16 bits
response body = little-endian FP32 scores [items, 3]
```

Bounded headers carry token count, item count, width, dtype, softmax choice,
prompt-token count, and optional timing metadata. The public Service exposes
only Triton; the binary endpoint is an internal implementation detail.

## Lifecycle

The topology determines restart scope, not the inference contract:

| Event | Two containers | One container |
| --- | --- | --- |
| SGLang process failure | Restart SGLang container; Triton reconnects | Supervisor terminates Triton and exits; orchestrator restarts all |
| Triton process failure | Restart Triton container | Supervisor terminates SGLang and exits; orchestrator restarts all |
| Triton model unload | SGLang remains loaded | SGLang remains loaded |
| Image update | Update either official image independently | Build and roll one combined image |

In the two-container option, the processes have independent container
lifecycles:

| Event | Triton effect | SGLang effect |
| --- | --- | --- |
| Triton model load | Creates CPU proxy instances and connections lazily | None |
| Triton model unload | Closes proxy connections | None |
| SGLang container restart | Existing sockets become stale | Recreates model and engine |
| Pod replacement | Recreates both containers | Recreates model and engine |

Unlike the integrated-worker design, reloading the Triton model does not
reload SGLang. Kubernetes owns downstream restart. The SGLang shim therefore
reports unhealthy when the engine is uninitialized, its event loop misses a
heartbeat, or a scoring timeout/internal failure is latched.

For the single-container option, `tini` and the Python supervisor own both
process groups. A child exit or persistent SGLang health failure shuts down
the sibling process and exits non-zero. Kubernetes therefore restarts the
whole Pod/container rather than attempting partial in-container recovery.

## Readiness and liveness

Use all of the following signals:

1. SGLang startup/readiness/liveness probes call the shim's `/health`.
2. Triton readiness checks `/v2/models/sglang_mis_rpc/ready`.
3. Pod readiness requires both containers.
4. Representative mixed-shape warmup completes before Service traffic.

The shim binds to loopback by default for a shared Kubernetes Pod. A kubelet
HTTP probe normally connects to the Pod IP, so the deployment guide uses an
`exec` probe that curls loopback inside the SGLang container.

One important boundary is deliberate: a downstream outage makes inference
fail but does not make Triton's model endpoint unready. Pod readiness still
falls because Kubernetes probes SGLang directly. Consumers running the two
services outside Kubernetes must monitor both endpoints.

## Failure behavior

| Failure | Request result | Automatic behavior |
| --- | --- | --- |
| One stale/reset connection | Usually succeeds | Triton closes and retries once |
| Two connection failures | Error | Retry budget is exhausted |
| SGLang HTTP 5xx | Error | No implicit replay of an application response |
| Malformed response | Error | Shape/metadata validation rejects it |
| SGLang timeout | Error | Shim health latches failure; Kubernetes can restart it |
| SGLang process exit | Error during outage | Container restart plus Triton reconnect |
| Triton proxy process exit | Triton instance failure | Triton/container lifecycle owns recovery |

The retry count is intentionally bounded. Increasing it without a request
deadline can amplify an overloaded or failing downstream service.

## Security boundary

- Bind Triton externally only through the intended Service or gateway.
- Keep port 19000 on Pod loopback or a private container network.
- Do not expose the test-only fault-control endpoint; it exists only in
  `tests/integration/fake_sglang_server.py`.
- Treat model repositories and mounted Python files as executable code.
- Pin container images by digest and review dependency/image updates together.

## Alternative integrated-worker path

The integrated path combines Triton with the separate `sglang_backend`
project and uses an isolated worker process. It is useful for backend research,
memfd comparisons, and Triton lifecycle experiments. The two-container path is
recommended when deployment simplicity and independent container ownership
are more important than a single-image lifecycle.
