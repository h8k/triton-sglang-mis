#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_DIR=${ARTIFACT_DIR:-${PROJECT_ROOT}/artifacts}
TRITON_URL=${TRITON_URL:-localhost:18000}
TRITON_GRPC_URL=${TRITON_GRPC_URL:-localhost:18001}
METRICS_URL=${METRICS_URL:-http://localhost:18002/metrics}
MODEL_REPOSITORY=${MODEL_REPOSITORY:-/models}
MODEL_NAME=${MODEL_NAME:-sglang_mis}
SERVER_LOG=${SERVER_LOG:-/tmp/triton.log}
TRITON_PID=${TRITON_PID:-}
SOAK_SECONDS=${SOAK_SECONDS:-14400}
LIFECYCLE_SOAK_CYCLES=${LIFECYCLE_SOAK_CYCLES:-100}

mkdir -p "${ARTIFACT_DIR}"
cd "${PROJECT_ROOT}"

COMMON_ARGS=(
  --run-integration
  --url "${TRITON_URL}"
  --grpc-url "${TRITON_GRPC_URL}"
  --metrics-url "${METRICS_URL}"
  --model "${MODEL_NAME}"
  --model-repository "${MODEL_REPOSITORY}"
  --server-log "${SERVER_LOG}"
  --keep-model-loaded
)
if [[ -n "${TRITON_PID}" ]]; then
  COMMON_ARGS+=(--triton-pid "${TRITON_PID}")
fi

if [[ "${SOAK_SECONDS}" != 0 ]]; then
  python3 -m pytest -sv \
    --junitxml="${ARTIFACT_DIR}/concurrency-soak.xml" \
    --soak-seconds "${SOAK_SECONDS}" \
    "${COMMON_ARGS[@]}" tests/stress
fi

if [[ "${LIFECYCLE_SOAK_CYCLES}" != 0 ]]; then
  python3 -m pytest -sv \
    --junitxml="${ARTIFACT_DIR}/lifecycle-soak.xml" \
    --cycles "${LIFECYCLE_SOAK_CYCLES}" \
    "${COMMON_ARGS[@]}" tests/lifecycle/test_load_unload.py
fi
