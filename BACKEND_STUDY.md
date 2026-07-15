# Triton 26.05 Backend Study

## Repositories

The study used shallow local checkouts of the matching official release
branches:

- [vLLM backend r26.05](https://github.com/triton-inference-server/vllm_backend/tree/r26.05)
- [ONNX Runtime backend r26.05](https://github.com/triton-inference-server/onnxruntime_backend/tree/r26.05)
- [Python backend r26.05](https://github.com/triton-inference-server/python_backend/tree/r26.05)
- [backend utilities r26.05](https://github.com/triton-inference-server/backend/tree/r26.05)
- [OpenVINO backend r26.05](https://github.com/triton-inference-server/openvino_backend/tree/r26.05)
- [Triton core r26.05](https://github.com/triton-inference-server/core/tree/r26.05)

## What the official backends do

### vLLM

The official vLLM backend is a Python-based backend, not a native C++ backend.
Its shared backend script is installed under `/opt/tritonserver/backends/vllm`
and is reused by model configurations that specify `backend: "vllm"`.

Its relevant lifecycle is:

1. Force decoupled transaction mode and disable Triton batching.
2. Start the vLLM async engine inside a dedicated asyncio thread.
3. Forward every request immediately and let vLLM own inflight batching.
4. Keep Triton response sending off the engine loop.
5. On finalize, signal shutdown, wait for inflight requests, leave the async
   engine context (which calls `AsyncLLM.shutdown()`), join response/metrics
   threads, and run `gc.collect()`.

The r26.05 CI test explicitly exercises load, unload, reload, inference, and a
second unload. This lifecycle coverage is an important part of why the backend
can be treated differently from an arbitrary Python model.

### ONNX Runtime

The ONNX Runtime backend is a native C++ `TRITONBACKEND` implementation. It has
separate `ModelState` and `ModelInstanceState` objects. Instance finalization
deletes the state, which releases bound tensors, run options, I/O binding, CUDA
memory information, and the `OrtSession`. A process-wide loader counts live
sessions and releases the ONNX Runtime environment only after the backend is
closing and the last session is gone.

This is deterministic C++ resource ownership. It does not create an embedded
Python interpreter per model instance.

### OpenVINO

The OpenVINO backend is also a native `TRITONBACKEND` implementation with
backend, model, and model-instance state released at their corresponding
finalize hooks. Its tests use pytest fixtures to build temporary model
repositories, start an isolated Triton container, parameterize device and
model format, and independently assert inference, readiness, and metadata.

Two practices were adopted here: test infrastructure is shared through
fixtures/helpers instead of one large scenario script, and model contract
tests are separated from lifecycle and destructive failure tests.

### Input-memory behavior

OpenVINO and ONNX Runtime do optimize this, but their topology differs from
the isolated SGLang worker. Both are native backends and use
`BackendInputCollector` in the same process as their inference runtime. When a
compatible contiguous buffer is available, OpenVINO constructs an `ov::Tensor`
over the collector buffer and explicitly avoids a new allocation. ONNX Runtime
constructs an `OrtValue` over the collector buffer and binds it with I/O
binding. The collector can still coalesce or copy fragmented batches and move
data when the requested memory placement differs; this is conditional
same-process buffer reuse, not `memfd` IPC to an external worker.

The vLLM backend is Python-based. It reads its mostly text/control inputs with
`as_numpy()` and keeps the vLLM engine in the same Python backend process. It
does not implement `memfd` for a second engine worker; it simply does not have
the additional stub-to-worker transfer introduced by this SGLang backend's
crash-containment boundary.

Triton system and CUDA shared-memory client extensions can supply request
buffers to any backend, and Python backend exposes DLPack for framework
interop. Neither facility automatically carries a buffer across this
backend's private worker process. This backend now implements that second hop
with its own bounded memfd arena: numeric data is copied once for ownership,
and the worker receives only dtype, shape, offset, and length descriptors.
This is separate from OpenVINO, ONNX Runtime, or vLLM functionality.

## SGLang finding

The initial MIS adapter followed the main vLLM ideas: one engine instance,
dedicated event and response threads, engine-owned inflight batching, inflight
draining, thread joins, engine shutdown, and garbage collection. It still
segfaulted after `finalize()`.

Minimal model isolation on Triton 26.05 / Python 3.12 produced:

| Imported code | Load/unload result |
| --- | --- |
| no-op Python | clean, 3/3 |
| PyTorch plus CUDA allocation | clean, 3/3 |
| `triton` | clean |
| `uvloop` | clean |
| `apache-tvm-ffi` 0.1.9 | segfault |
| `apache-tvm-ffi` 0.1.12 | segfault |
| `sgl_kernel` | segfault |
| `flashinfer` | segfault |
| `sglang` without constructing an Engine | segfault, 3/3 |

The stack is `PyObject_GC_Del -> triton::backend::python::Stub::~Stub()`. The
problem occurs from an import alone, so changing async scheduling, transaction
mode, or SGLang shutdown ordering cannot fix it.

## Failed containment and the selected boundary

An early experiment called `os._exit(0)` from the model's `finalize()`. It
suppressed the interpreter segfault, but it also skipped Python-backend IPC and
health-thread cleanup. Triton retained live model state and could exhaust its
server exit timeout. A patched r26.05 stub proved that exiting after its IPC
cleanup but before `Stub::DestroyInstance()` avoids both symptoms, but requiring
a custom Triton binary conflicts with the desired vLLM-style source install.

The selected implementation moves the unsafe runtime across a process
boundary instead:

```text
stock Triton Python stub -> model.py -> private Unix socket -> worker.py
                                                        -> SGLang children
```

`model.py` imports neither SGLang, PyTorch, TVM-FFI, `sgl_kernel`, nor
FlashInfer. It retains Triton request, response, metrics, admission, readiness,
and lifecycle state. `worker.py` owns the SGLang Engine and its process group.
After explicit Engine cleanup, only that isolated worker uses `os._exit()` to
avoid the broken extension destructor. The stock stub is left to perform its
normal IPC cleanup and destruction.

Validation on the L40S pod with the unmodified distributed r26.05 Python stub:

- three Qwen3-0.6B load/infer/unload cycles, in-flight unload, and unrelated
  Python-model isolation passed with zero new segfaults;
- killing the scheduler failed pending work with `UNAVAILABLE`, automatically
  unloaded the SGLang model, reaped the worker group, and left Triton live;
- invalid config, version, and Engine arguments affected only the invalid
  model and retained the full traceback; and
- graceful Triton SIGTERM while loaded reached zero live models in four seconds
  without the 30-second exit timeout.

## Production recommendation

Package the adapter as a Python-based backend named `sglang`, following the
same source-copy layout as vLLM:

```text
/opt/tritonserver/backends/sglang/model.py
/opt/tritonserver/backends/sglang/worker.py
model_repository/<model>/config.pbtxt  # backend: "sglang"
model_repository/<model>/1/model.json
model_repository/<model>/1/adapter.py   # task-specific SGLang call
```

The external worker recommendation is now implemented without a native build.
The private socket carries array descriptors while a bounded memfd arena owns
numeric request pages. Object/string inputs retain pickle fallback. A native
C++ backend is optional for that control plane; it must not embed SGLang's
Python runtime in the Triton process.

On the exact current L40S pod, direct SGLang reran at 13,198 items/s. Triton
with BF16 binary HTTP and memfd worker transport reached 10,406 items/s. Stage
timing showed 23.69 ms inside adapter plus SGLang versus 22.73 ms for direct
Engine, so the isolated Engine itself retained direct-call performance. The
remainder was the ownership boundary and Triton/Python request and response
handling.

## Implemented production-pilot structure

The recommendation above has now been implemented in this workspace:

- the reusable implementation is now isolated in sibling
  `../sglang_backend/src/model.py` and `../sglang_backend/src/worker.py`;
- the Qwen3 MIS `async_score` contract lives only in
  `model_repository/sglang_mis/1/adapter.py`;
- the model config uses `backend: "sglang"`;
- the pod resolves the backend from
  `/opt/tritonserver/backends/sglang/model.py` at startup;
- custom request/inflight metrics are exposed and explicitly unregistered;
- worker/scheduler/detokenizer and both IPC-thread failures automatically
  unload the model;
- pending requests receive `UNAVAILABLE` on worker failure;
- admission is bounded by both request count and owned input bytes;
- model topology and engine configuration fail closed before starting the
  SGLang worker;
- finalization has bounded request drain and worker-process deadlines;
- SGLang initialization failure exits only the isolated worker and records the
  original Python traceback, leaving the stock stub, loaded models, and Triton
  unaffected;
- pytest suites separately cover repository contracts, functional inference,
  checkpoint accuracy, metrics, lifecycle, model isolation, invalid
  initialization, GPU cleanup, log segfault checks, worker fault injection,
  and opt-in soak gates. `tests/production_smoke.py` is only a compatibility
  runner.

The L40S validation also covered a graceful Triton server restart. The fresh
server reported both `python` and `sglang` in its backend table, loaded the
model at startup, and completed inference before and after lifecycle tests.
