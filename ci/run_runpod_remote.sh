#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-/workspace/sglang-ci}
MIS_ROOT="${ROOT}/triton_sglang_mis"
BACKEND_ROOT="${ROOT}/sglang_backend"
ARTIFACT_DIR="${MIS_ROOT}/artifacts"
SERVER_LOG="${ARTIFACT_DIR}/triton.log"
TRITON_PID=

mkdir -p "${ARTIFACT_DIR}"

finish() {
  local status=$?
  nvidia-smi >"${ARTIFACT_DIR}/nvidia-smi.txt" 2>&1 || true
  if [[ -n "${TRITON_PID}" ]] && kill -0 "${TRITON_PID}" 2>/dev/null; then
    kill -TERM "${TRITON_PID}" 2>/dev/null || true
    wait "${TRITON_PID}" || true
  fi
  if [[ -f "${SERVER_LOG}" ]]; then
    cp "${SERVER_LOG}" "${ARTIFACT_DIR}/triton-final.log" || true
    printf '\n===== triton-final.log =====\n' >&2
    cat "${SERVER_LOG}" >&2 || true
    bash "${MIS_ROOT}/ci/assert_clean_shutdown.sh" "${SERVER_LOG}" || status=$?
  fi
  exit "${status}"
}
trap finish EXIT

# Triton client 2.69 pins older grpc/protobuf versions than SGLang. Isolate the
# test driver so installing client extras cannot mutate the backend runtime.
TEST_VENV="${ROOT}/test-venv"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install --yes python3.12-venv

TRITON_ROOT=/opt/tritonserver \
TRITON_SERVER_VERSION=2.69.0 \
RUNTIME_DIR=/opt/sglang-runtime \
RUNTIME_PYTHON=/usr/bin/python3 \
  bash "${BACKEND_ROOT}/deploy/install.sh"
/opt/sglang-runtime/bin/python \
  /opt/sglang-runtime/verify_runtime.py --require-cuda

python3 -m venv "${TEST_VENV}"
"${TEST_VENV}/bin/python" -m pip install --no-cache-dir \
  -r "${MIS_ROOT}/tests/requirements.txt"
"${TEST_VENV}/bin/python" -m pip check
export PATH="${TEST_VENV}/bin:${PATH}"

MODEL_REPOSITORY="${MIS_ROOT}/model_repository" \
  bash "${MIS_ROOT}/deploy/start_server.sh" >"${SERVER_LOG}" 2>&1 &
TRITON_PID=$!
export TRITON_PID

for _ in $(seq 1 300); do
  if curl --fail --silent localhost:8000/v2/models/sglang_mis/ready >/dev/null; then
    break
  fi
  if ! kill -0 "${TRITON_PID}" 2>/dev/null; then
    echo "Triton exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done
curl --fail --silent localhost:8000/v2/models/sglang_mis/ready >/dev/null

export ARTIFACT_DIR SERVER_LOG
export TRITON_URL=localhost:8000
export TRITON_GRPC_URL=localhost:8001
export METRICS_URL=http://localhost:8002/metrics
export MODEL_REPOSITORY="${MIS_ROOT}/model_repository"
export RUN_FAULT_TESTS=1

test_status=0
bash "${MIS_ROOT}/ci/run_gpu_tests.sh" || test_status=$?

if [[ "${test_status}" == 0 ]]; then
  bash "${MIS_ROOT}/ci/run_mis_benchmark.sh" || true
fi

if [[ "${SOAK_SECONDS:-0}" != 0 || "${LIFECYCLE_SOAK_CYCLES:-0}" != 0 ]]; then
  bash "${MIS_ROOT}/ci/run_soak_tests.sh" || test_status=$?
fi

exit "${test_status}"
