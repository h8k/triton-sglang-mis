#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_DIR=${ARTIFACT_DIR:-${PROJECT_ROOT}/artifacts}
TRITON_URL=${TRITON_URL:-localhost:18000}
TRITON_GRPC_URL=${TRITON_GRPC_URL:-localhost:18001}
METRICS_URL=${METRICS_URL:-http://localhost:18002/metrics}
MODEL_REPOSITORY=${MODEL_REPOSITORY:-/models}
MODEL_NAME=${MODEL_NAME:-sglang_mis}
SERVER_LOG=${SERVER_LOG:-/tmp/triton.log}
TRITON_PID=${TRITON_PID:-}
RUN_FAULT_TESTS=${RUN_FAULT_TESTS:-0}
GOLDEN_FILE=${GOLDEN_FILE:-}

mkdir -p "${ARTIFACT_DIR}"
cd "${PROJECT_ROOT}"

COMMON_ARGS=(
  --maxfail=1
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
if [[ -n "${GOLDEN_FILE}" ]]; then
  COMMON_ARGS+=(--golden-file "${GOLDEN_FILE}")
fi

ret=0
for suite in functional accuracy metrics cancellation lifecycle; do
  if ! python3 -m pytest -sv \
    --junitxml="${ARTIFACT_DIR}/${suite}.xml" \
    "${COMMON_ARGS[@]}" "tests/${suite}"; then
    ret=1
    break
  fi
done

if [[ "${ret}" == 0 && "${RUN_FAULT_TESTS}" == 1 ]]; then
  if ! python3 -m pytest -sv \
    --junitxml="${ARTIFACT_DIR}/fault.xml" \
    --fault-injection "${COMMON_ARGS[@]}" tests/fault; then
    ret=1
  fi
fi

exit "${ret}"
