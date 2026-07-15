# Operations checklist

## Required pins

- Triton Server: `26.05` / `2.69.0`
- Python: `3.12`
- SGLang: `0.5.14`
- `apache-tvm-ffi`: `0.1.9` through the SGLang dependency pin

Critical Python packages observed in the validated image are recorded in
`../sglang_backend/deploy/constraints-26.05.txt` and installed only in
`/opt/sglang-runtime`. The stock stub starts that isolated interpreter, which
checks guarded Triton, SGLang, `apache-tvm-ffi`, and Python versions. An upgrade
requires changing the image constraints and model parameters together.

Do not roll a Triton or SGLang upgrade without rerunning the full GPU, fault,
lifecycle, soak, and graceful-shutdown gates. The external-worker design no
longer depends on a patched or privately ordered Triton stub, but this service
is still fail-closed to the one validated runtime matrix.

## Pod configuration

- Give Triton at least 30 seconds of termination grace.
- Use a sufficiently large `/dev/shm` allocation for Triton's normal IPC;
  start with 2 GB and measure production tensor sizes and concurrency.
- Keep one `KIND_MODEL` instance per SGLang engine unless GPU allocation and
  model parallelism have been explicitly designed for multiple instances. The
  current release rejects anything other than one instance on one GPU.
- Set `MAX_INFLIGHT_BYTES` from the pod's CPU memory budget in addition to
  `MAX_INFLIGHT_REQUESTS`; request-count limits alone do not bound `[N, 1024]`
  tensor memory. Set `WORKER_SHARED_MEMORY_BYTES` from the same budget. Numeric
  inputs are copied once into this memfd arena; object/string inputs can still
  create transient pickle copies, so do not equate the owned-input gauge with
  total resident memory.
- Keep `METRICS_UPDATE_INTERVAL_MS` large enough that custom metric publication
  stays off the request hot path. Metrics are eventually consistent within
  this interval.
- `WORKER_GC_MODE=freeze_disable` reduced steady latency and matches the direct
  benchmark. Monitor worker RSS during the multi-hour soak because cyclic GC is
  intentionally disabled after Engine initialization.
- Keep `DRAIN_TIMEOUT_SECONDS` below `FINALIZE_TIMEOUT_SECONDS`, and keep the
  latter below the pod's termination grace period.
- Warm the model with a representative request before adding the pod to the
  service endpoint.
- Keep model control mode explicit for controlled load/unload and recovery.

## Probes and alerts

- Liveness: Triton `/v2/health/live`.
- Readiness: model `/v2/models/<model>/ready`, not only server liveness.
- Alert when `sglang_backend_requests_failed_total` increases.
- Alert on sustained `sglang_backend_inflight_requests` near
  `MAX_INFLIGHT_REQUESTS`.
- Alert on sustained `sglang_backend_inflight_bytes` near `MAX_INFLIGHT_BYTES`.
- Alert when the model becomes unavailable while Triton remains live; the
  worker monitor intentionally auto-unloads a failed model.
- Treat an `UNAVAILABLE` repository entry together with a
  `worker initialization failed` traceback as a model configuration or
  dependency failure. Do not restart healthy Triton models to recover it.
- Recovery automation may call the repository load API after the pod has
  enough free GPU memory and the previous version is fully unavailable.

## Release gates

Before production traffic, require:

1. Accuracy parity with the target checkpoint outside and inside Triton.
2. At least 100 load/infer/unload cycles with zero new segfaults and no GPU or
   child-process residue.
3. A multi-hour concurrency soak using the production item-count distribution.
4. Scheduler fault injection during both idle and inflight states.
5. Graceful pod termination while idle and with admitted requests in flight.
6. A decision on client cancellation: the current SGLang score API does not
   expose a request ID that the backend can use for explicit scheduler abort.
7. Verify the bounded memfd worker arena under the production maximum request
   size and concurrency, including capacity rejection and worker crash.
8. A clean final Triton stop accepted by `ci/assert_clean_shutdown.sh`.

## Rollback

The backend is isolated from ONNX and vLLM models. Roll back by unloading only
the SGLang model and deploying the previous container or backend source
directory. If the model is unavailable because a worker failed, Triton and
unrelated models stay live; do not restart the whole Triton process unless
model reload also fails.
