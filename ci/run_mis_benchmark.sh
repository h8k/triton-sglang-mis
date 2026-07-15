#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_DIR=${ARTIFACT_DIR:-${PROJECT_ROOT}/artifacts}
PYTHON_BIN=${PYTHON_BIN:-python3}
TRITON_URL=${TRITON_URL:-localhost:8000}
MODEL_NAME=${MODEL_NAME:-sglang_mis}
MODEL_REPOSITORY=${MODEL_REPOSITORY:-${PROJECT_ROOT}/model_repository}
BENCHMARK_ITEMS=${BENCHMARK_ITEMS:-300}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-100}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-10}
BENCHMARK_CONCURRENCIES=${BENCHMARK_CONCURRENCIES:-"1 2 4 8"}
BENCHMARK_TRANSPORTS=${BENCHMARK_TRANSPORTS:-"memfd pickle"}
RESULT_DIR="${ARTIFACT_DIR}/benchmark"
MODEL_CONFIG="${MODEL_REPOSITORY}/${MODEL_NAME}/config.pbtxt"
ORIGINAL_CONFIG=$(mktemp)

mkdir -p "${RESULT_DIR}"
PYTHON_BIN="${PYTHON_BIN}" \
  bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
  "${RESULT_DIR}/system-snapshot"
cp "${MODEL_CONFIG}" "${ORIGINAL_CONFIG}"

wait_ready() {
  for _ in $(seq 1 300); do
    if curl --fail --silent "${TRITON_URL}/v2/models/${MODEL_NAME}/ready" >/dev/null; then
      return 0
    fi
    sleep 1
  done
  return 1
}

set_transport() {
  local transport=$1
  curl --fail --silent --request POST \
    "${TRITON_URL}/v2/repository/models/${MODEL_NAME}/unload" >/dev/null
  "${PYTHON_BIN}" "${PROJECT_ROOT}/ci/set_worker_transport.py" \
    "${MODEL_CONFIG}" "${transport}"
  curl --fail --silent --request POST \
    "${TRITON_URL}/v2/repository/models/${MODEL_NAME}/load" >/dev/null
  wait_ready
}

restore_transport() {
  curl --silent --request POST \
    "${TRITON_URL}/v2/repository/models/${MODEL_NAME}/unload" >/dev/null || true
  cp "${ORIGINAL_CONFIG}" "${MODEL_CONFIG}"
  curl --silent --request POST \
    "${TRITON_URL}/v2/repository/models/${MODEL_NAME}/load" >/dev/null || true
  rm -f "${ORIGINAL_CONFIG}"
}
trap restore_transport EXIT
nvidia-smi \
  --query-gpu=timestamp,name,uuid,driver_version,pstate,power.limit,clocks.sm,clocks.mem,memory.total \
  --format=csv >"${RESULT_DIR}/gpu.csv" 2>&1 || true
nvidia-smi -q >"${RESULT_DIR}/nvidia-smi-q.txt" 2>&1 || true

status=0
for transport in ${BENCHMARK_TRANSPORTS}; do
  transport_dir="${RESULT_DIR}/${transport}"
  mkdir -p "${transport_dir}"
  if ! set_transport "${transport}"; then
    status=1
    printf 'Failed to load %s transport\n' "${transport}" \
      >"${transport_dir}/BENCHMARK_FAILED.txt"
    continue
  fi
  for concurrency in ${BENCHMARK_CONCURRENCIES}; do
    output="${transport_dir}/c${concurrency}.json"
    error_log="${transport_dir}/c${concurrency}.stderr.txt"
    if ! "${PYTHON_BIN}" "${PROJECT_ROOT}/client.py" \
      --url "${TRITON_URL}" --model "${MODEL_NAME}" \
      --items "${BENCHMARK_ITEMS}" --requests "${BENCHMARK_REQUESTS}" \
      --warmups "${BENCHMARK_WARMUPS}" --concurrency "${concurrency}" \
      --embedding-format bf16-bits >"${output}" 2>"${error_log}"; then
      status=1
      rm -f "${output}"
    fi
  done
  if compgen -G "${transport_dir}/c*.json" >/dev/null; then
    jq -s --arg transport "${transport}" \
      'map(. + {transport: $transport}) | sort_by(.concurrency)' \
      "${transport_dir}"/c*.json >"${transport_dir}/summary.json"
  fi
done

if compgen -G "${RESULT_DIR}/*/summary.json" >/dev/null; then
  jq -s 'add | sort_by(.transport, .concurrency)' \
    "${RESULT_DIR}"/*/summary.json >"${RESULT_DIR}/comparison.json"
  jq -r \
    '["transport","concurrency","mean_ms","p50_ms","p95_ms","p99_ms","items_per_second","requests_per_second"],
     (.[] | [.transport,.concurrency,.mean_ms,.p50_ms,.p95_ms,.p99_ms,.items_per_second,.requests_per_second]) | @csv' \
    "${RESULT_DIR}/comparison.json" >"${RESULT_DIR}/comparison.csv"
fi

if [[ "${status}" != 0 ]]; then
  printf '%s\n' "One or more informational MIS benchmark cases failed" \
    >"${RESULT_DIR}/BENCHMARK_FAILED.txt"
fi

# Performance is host-dependent and informational; never gate correctness CI.
exit 0
