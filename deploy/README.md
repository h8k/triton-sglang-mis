# Deployment

All options use the same SGLang shim and binary-RPC Triton Python model:

```text
deploy/
├── common/              # shared runtime (do not copy it twice)
│   ├── sglang/
│   └── triton_model/
├── two_container/
│   └── compose.yml      # recommended: official images
├── single_container/
│   ├── compose.yml
│   ├── Dockerfile
│   └── entrypoint.py    # starts and stops both processes
├── python_model_managed/
    ├── compose.yml
    ├── Dockerfile
    └── sglang_runtime/  # one lifecycle controller owns SGLang
        ├── config.pbtxt
        └── 1/
            ├── manager.py
            └── model.py
└── python_model_managed_single_model/
    ├── compose.yml
    ├── Dockerfile
    └── triton_model/    # one instance owns SGLang and serves requests
```

Triton never imports SGLang. Its Python model sends binary HTTP requests to
the SGLang shim. Only SGLang owns the GPU.

## Option 1: two containers (recommended)

```bash
docker compose -f deploy/two_container/compose.yml up -d
curl -f http://127.0.0.1:18000/v2/models/sglang_mis_rpc/ready
```

- no custom image build;
- Triton and SGLang can restart independently; and
- only the SGLang container receives the GPU.

In one Kubernetes Pod, bind the shim to `127.0.0.1:19000`, probe both the shim
and Triton, and expose only Triton.

## Option 2: one container

```bash
docker compose -f deploy/single_container/compose.yml up -d --build
curl -f http://127.0.0.1:18000/v2/models/sglang_mis_rpc/ready
```

The image is based on Triton 26.05. `entrypoint.py` starts SGLang, waits for
health, runs one 300-item warmup, and then starts Triton. If either process
exits or SGLang stays unhealthy, it stops both and exits non-zero. Kubernetes
can therefore restart the whole container.

Use one combined probe:

```yaml
livenessProbe:
  exec:
    command:
      - sh
      - -c
      - >-
        curl -fsS http://127.0.0.1:19000/health &&
        curl -fsS http://127.0.0.1:8000/v2/health/live
```

The one-container option requires a larger custom image and cannot restart
SGLang independently. Triton model unload also does not release the GPU;
stopping the container does.

## Option 3: split lifecycle and request models (experimental)

```bash
docker compose -f deploy/python_model_managed/compose.yml up -d --build
curl -f http://127.0.0.1:18000/v2/models/sglang_mis_rpc/ready
```

This image starts Triton directly and loads two Python models. The
`sglang_runtime` model has exactly one instance and owns the SGLang lifecycle.
During initialization it starts the shim in a new process session, waits for
health, and runs the same 300-item warmup. The separate `sglang_mis_rpc` model
keeps the shared eight-instance configuration and sends requests directly to
the one SGLang shim over loopback binary HTTP. The controller is not on the
inference data path, and the proxy model does not start child processes.

Runtime model unload sends `SIGTERM` to the shim so `Engine.shutdown()` can
stop its children in order, waits up to 35 seconds, and then uses `SIGKILL` on
the whole process group if required. The shim also watches its controller
Python-stub parent and shuts down if that parent disappears unexpectedly.

The crash-containment boundary follows the validated `sglang_backend` design:
the stock Triton stub imports none of SGLang, PyTorch, TVM-FFI, FlashInfer, or
SGLang kernels. Only the child interpreter imports that runtime. It validates
the pinned Python/SGLang/TVM-FFI versions before import, supervises SGLang's
scheduler and detokenizer PIDs, explicitly calls `Engine.shutdown()`, and then
uses `os._exit()` inside the isolated child so unsafe extension destructors
never run in the stock Triton stub.

`sglang_runtime/config.pbtxt` deliberately declares one `KIND_CPU` controller
instance. Each additional controller would otherwise start another SGLang
engine and contend for the same GPU and port. The shared
`common/triton_model/config.pbtxt` independently declares eight proxy
instances, so concurrent inference is not serialized by lifecycle ownership.
No Triton BLS hop or tensor copy through the controller is involved.

If the shim or one of its scheduler/detokenizer children exits unexpectedly,
the controller monitor unloads `sglang_mis_rpc` first and then unloads itself.
Both model readiness endpoints then become false. Use the combined
SGLang/Triton liveness probe shown above so the container orchestrator restarts
the unit and reloads the explicitly controlled models.

The following model parameters can be changed in
`deploy/python_model_managed/sglang_runtime/config.pbtxt`: `SGLANG_PYTHON`,
`SGLANG_SHIM`, `SGLANG_ENGINE_CONFIG`, `SGLANG_STARTUP_TIMEOUT`, and
`SGLANG_SHUTDOWN_TIMEOUT`. The `EXPECTED_*_VERSION` parameters are fail-closed
runtime guards. `SGLANG_DEPENDENT_MODELS` lists proxy models that must be
unloaded before the controller after an unexpected engine exit.

For manual lifecycle operations, unload `sglang_mis_rpc` before
`sglang_runtime`. Load `sglang_runtime` and wait for readiness before loading
`sglang_mis_rpc` again:

```bash
curl -X POST http://127.0.0.1:18000/v2/repository/models/sglang_mis_rpc/unload
curl -X POST http://127.0.0.1:18000/v2/repository/models/sglang_runtime/unload
curl -X POST http://127.0.0.1:18000/v2/repository/models/sglang_runtime/load
curl -f http://127.0.0.1:18000/v2/models/sglang_runtime/ready
curl -X POST http://127.0.0.1:18000/v2/repository/models/sglang_mis_rpc/load
```

## Option 4: one Python model owns SGLang and inference (experimental)

```bash
docker compose -f deploy/python_model_managed_single_model/compose.yml up -d --build
curl -f http://127.0.0.1:18000/v2/models/sglang_mis_rpc/ready
```

This is the simpler, previously validated topology. Triton loads only one
model, `sglang_mis_rpc`, with exactly one Python instance. That instance starts
and stops the isolated SGLang child and also forwards every inference request
to it. There is no separate `sglang_runtime` model and no custom entrypoint.
Unloading `sglang_mis_rpc` therefore releases the SGLang process and GPU
allocation together.

The model wrapper reuses the shared binary proxy and the same lifecycle
manager as Option 3, including process-session isolation, ordered graceful
shutdown, bounded process-group `SIGKILL`, parent monitoring, child-process
monitoring, and fail-closed runtime version checks.

The simplicity has a known throughput cost: one synchronous Triton Python
instance serializes the request path. On the validated L40S workload it
saturated near 13,000 items/s at concurrency eight, compared with about 40,500
items/s for Option 3's eight proxy instances. See the
[single-model baseline](../docs/benchmarks/aws-g6e-python-model-managed-2026-07-15.md)
and [split-model result](../docs/benchmarks/aws-g6e-python-model-managed-proxy-pool-2026-07-15.md).

Stop any option by replacing `up -d` with `down` in its command.
