# Test suites

The test layout follows the separation used by Triton's vLLM backend and the
fixture-driven approach used by the OpenVINO backend.

| Suite | Purpose | GPU | Destructive |
| --- | --- | ---: | ---: |
| `unit/` | Qwen3 MIS adapter and model-repository contracts | No | No |
| CPU container integration | Real Triton load, RPC fault injection, and recovery | No | Containers only |
| `functional/` | Scores, invalid inputs, concurrency, metadata, readiness | Yes | No |
| `accuracy/` | Checkpoint-specific golden score comparison | Yes | No |
| `metrics/` | Metric registration and request accounting | Yes | No |
| `cancellation/` | Client cancel cleanup and response-loop continuity | Yes | No |
| `lifecycle/` | Repeated load/unload, inflight drain, other-model isolation | Yes | Model only |
| `fault/` | Invalid initialization and scheduler process failure | Yes | Yes |
| `stress/` | Opt-in sustained concurrency soak | Yes | Yes |

Run CPU-only tests:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/python -m pytest -q tests/unit
```

Run the CPU-only real-Triton fault suite on a Linux Docker host:

```bash
.venv/bin/python -m pip install "tritonclient[http]==2.69.0"
PATH="$PWD/.venv/bin:$PATH" bash ci/run_standalone_triton_container_test.sh
```

This suite uses the official Triton container and a deterministic fake SGLang
server. It injects connection resets, timeouts, HTTP errors, corrupt response
metadata and bodies, downstream process replacement/outage, and Triton model
unload/load. The suite does not require a GPU.

Run integration tests against an existing Triton instance:

```bash
python3 -m pytest -sv \
  --run-integration \
  --url localhost:18000 \
  --metrics-url http://localhost:18002/metrics \
  --model-repository /models \
  --server-log /tmp/triton.log \
  --triton-pid "$TRITON_PID" \
  tests/functional tests/metrics tests/lifecycle
```

Fault injection is opt-in:

```bash
python3 -m pytest -sv \
  --run-integration --fault-injection \
  --model-repository /models \
  tests/fault
```

Accuracy tests require an NPZ file with `query_ids`, `item_embeds`, `scores`,
and `apply_softmax` arrays. Golden data must be produced from the exact target
checkpoint and dependency versions.

The cancellation suite verifies cleanup and continued service. SGLang 0.5.14
does not expose the internal MIS request ID through `async_score`, so it cannot
yet assert that cancelled GPU work was scheduler-aborted.

Long-running release gates are separate from per-change GPU tests:

```bash
SOAK_SECONDS=14400 LIFECYCLE_SOAK_CYCLES=100 \
  bash ci/run_soak_tests.sh
```

`ci/assert_clean_shutdown.sh` must be run after the final graceful Triton stop.
It rejects segfaults, exit-timeout messages, missing model unload completion,
or a shutdown that never reaches zero live models.
