# Deployment

Both options use the same SGLang shim and Triton Python model:

```text
deploy/
├── common/              # shared runtime (do not copy it twice)
│   ├── sglang/
│   └── triton_model/
├── two_container/
│   └── compose.yml      # recommended: official images
└── single_container/
    ├── compose.yml
    ├── Dockerfile
    └── entrypoint.py    # starts and stops both processes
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

Stop either option by replacing `up -d` with `down` in its command.
