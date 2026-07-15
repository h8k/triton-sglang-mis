#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_ROOT=${WORKSPACE_ROOT:-$(dirname -- "${PROJECT_ROOT}")}
BACKEND_ROOT=${BACKEND_ROOT:-${WORKSPACE_ROOT}/sglang_backend}
RESULT_DIR=${RESULT_DIR:-${PROJECT_ROOT}/artifacts/aws-g6e-comparison-$(date -u +%Y%m%dT%H%M%SZ)}
PYTHON_BIN=${PYTHON_BIN:-python3}
COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME:-triton_sglang_mis}
MEMFD_IMAGE=${MEMFD_IMAGE:-triton-sglang-mis:memfd-g6e}
MEMFD_CONTAINER=${MEMFD_CONTAINER:-triton-memfd-g6e}
BUILD_MEMFD_IMAGE=${BUILD_MEMFD_IMAGE:-1}
BENCHMARK_ITEMS=${BENCHMARK_ITEMS:-"10 50 100 200 300 500"}
BENCHMARK_CONCURRENCIES=${BENCHMARK_CONCURRENCIES:-"1 2 4 8"}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-100}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-10}
COMPOSE=(docker compose -p "${COMPOSE_PROJECT_NAME}" -f "${PROJECT_ROOT}/compose.rpc.yml")
MONITOR_PID=""

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'Missing required command: %s\n' "$1" >&2
    exit 1
  fi
}

for command in docker curl jq nvidia-smi "${PYTHON_BIN}"; do
  require_command "${command}"
done
"${PYTHON_BIN}" -c 'import numpy, tritonclient.http' >/dev/null

if [[ -d "${RESULT_DIR}" ]] && [[ -n $(find "${RESULT_DIR}" -mindepth 1 -print -quit) ]]; then
  printf 'RESULT_DIR must be empty: %s\n' "${RESULT_DIR}" >&2
  exit 1
fi

if [[ ! -d "${BACKEND_ROOT}" ]]; then
  printf 'Missing sibling backend checkout: %s\n' "${BACKEND_ROOT}" >&2
  exit 1
fi
if [[ $(basename -- "${PROJECT_ROOT}") != "triton_sglang_mis" ]] || \
   [[ $(basename -- "${BACKEND_ROOT}") != "sglang_backend" ]]; then
  printf '%s\n' \
    'Docker build context requires sibling directories named triton_sglang_mis and sglang_backend.' >&2
  exit 1
fi

stop_monitor() {
  if [[ -n "${MONITOR_PID}" ]]; then
    kill "${MONITOR_PID}" >/dev/null 2>&1 || true
    wait "${MONITOR_PID}" >/dev/null 2>&1 || true
    MONITOR_PID=""
  fi
}

wait_ready() {
  local url=$1
  for _ in $(seq 1 180); do
    if curl --fail --silent "${url}" >/dev/null; then
      return 0
    fi
    sleep 2
  done
  printf 'Timed out waiting for %s\n' "${url}" >&2
  return 1
}

restore_binary() {
  stop_monitor
  docker rm -f "${MEMFD_CONTAINER}" >/dev/null 2>&1 || true
  "${COMPOSE[@]}" up -d >/dev/null 2>&1 || true
}
trap restore_binary EXIT

record_environment() {
  mkdir -p "${RESULT_DIR}"
  WORKSPACE_ROOT="${WORKSPACE_ROOT}" \
    BACKEND_ROOT="${BACKEND_ROOT}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
    "${RESULT_DIR}/system-snapshot"
  {
    printf 'kernel_name=%s\n' "$(uname -s)"
    printf 'kernel_release=%s\n' "$(uname -r)"
    printf 'machine=%s\n' "$(uname -m)"
    docker --version
    docker compose version
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total \
      --format=csv,noheader
    printf 'triton_sglang_mis_commit=%s\n' \
      "$(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
    printf 'sglang_backend_commit=%s\n' \
      "$(git -C "${BACKEND_ROOT}" rev-parse HEAD)"
  } >"${RESULT_DIR}/environment.txt"
  nvidia-smi -q >"${RESULT_DIR}/nvidia-smi-q.txt"
}

prime() {
  local url=$1
  local model=$2
  local output=$3
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" "${PROJECT_ROOT}/client.py" \
    --url "${url}" --model "${model}" \
    --items 300 --requests 1 --warmups 0 --concurrency 1 \
    --embedding-format bf16-bits >"${output}"
}

run_sweep() {
  local path_name=$1
  local url=$2
  local model=$3
  local path_dir="${RESULT_DIR}/${path_name}"
  mkdir -p "${path_dir}/results"
  nvidia-smi dmon -s pucvmet -d 1 >"${path_dir}/gpu-dmon.txt" 2>&1 &
  MONITOR_PID=$!

  for items in ${BENCHMARK_ITEMS}; do
    for concurrency in ${BENCHMARK_CONCURRENCIES}; do
      printf '%s items=%s concurrency=%s\n' \
        "${path_name}" "${items}" "${concurrency}"
      PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" \
        "${PROJECT_ROOT}/client.py" \
        --url "${url}" --model "${model}" \
        --items "${items}" --requests "${BENCHMARK_REQUESTS}" \
        --warmups "${BENCHMARK_WARMUPS}" --concurrency "${concurrency}" \
        --embedding-format bf16-bits \
        >"${path_dir}/results/i${items}-c${concurrency}.json" \
        2>"${path_dir}/results/i${items}-c${concurrency}.stderr.txt"
    done
  done
  stop_monitor

  jq -s 'sort_by(.items, .concurrency)' \
    "${path_dir}"/results/*.json >"${path_dir}/summary.json"
  jq -r '
    ["items","concurrency","mean_ms","p50_ms","p95_ms","p99_ms","items_per_second","requests_per_second"],
    (.[] | [.items,.concurrency,.mean_ms,.p50_ms,.p95_ms,.p99_ms,.items_per_second,.requests_per_second]) | @csv' \
    "${path_dir}/summary.json" >"${path_dir}/summary.csv"
}

record_environment
"${COMPOSE[@]}" up -d
wait_ready "http://localhost:18000/v2/models/sglang_mis_rpc/ready"
prime localhost:18000 sglang_mis_rpc "${RESULT_DIR}/binary-prime.json"

if [[ "${BUILD_MEMFD_IMAGE}" == "1" ]]; then
  docker build -f "${PROJECT_ROOT}/deploy/Dockerfile" \
    -t "${MEMFD_IMAGE}" "${WORKSPACE_ROOT}"
fi
docker image inspect "${MEMFD_IMAGE}" >"${RESULT_DIR}/memfd-image.json"

run_sweep binary-rpc localhost:18000 sglang_mis_rpc
"${COMPOSE[@]}" logs >"${RESULT_DIR}/binary-rpc/compose.log" 2>&1
"${COMPOSE[@]}" down

docker rm -f "${MEMFD_CONTAINER}" >/dev/null 2>&1 || true
docker run -d --name "${MEMFD_CONTAINER}" \
  --gpus all --net host --shm-size=2g \
  -e HF_HOME=/cache/huggingface \
  -v "${COMPOSE_PROJECT_NAME}_huggingface-cache:/cache/huggingface" \
  -v "${PROJECT_ROOT}/model_repository:/models:ro" \
  "${MEMFD_IMAGE}" >"${RESULT_DIR}/memfd-container-id.txt"
wait_ready "http://localhost:8000/v2/models/sglang_mis/ready"
prime localhost:8000 sglang_mis "${RESULT_DIR}/memfd-prime.json"
run_sweep memfd localhost:8000 sglang_mis
docker logs "${MEMFD_CONTAINER}" >"${RESULT_DIR}/memfd/container.log" 2>&1
docker inspect "${MEMFD_CONTAINER}" >"${RESULT_DIR}/memfd/container-inspect.json"

docker rm -f "${MEMFD_CONTAINER}" >/dev/null
"${COMPOSE[@]}" up -d
wait_ready "http://localhost:18000/v2/models/sglang_mis_rpc/ready"

jq -s '
  (.[0] | map(. + {path: "binary-rpc"})) +
  (.[1] | map(. + {path: "memfd"})) |
  sort_by(.items, .concurrency, .path)' \
  "${RESULT_DIR}/binary-rpc/summary.json" \
  "${RESULT_DIR}/memfd/summary.json" >"${RESULT_DIR}/comparison.json"
jq -r '
  ["path","items","concurrency","mean_ms","p50_ms","p95_ms","p99_ms","items_per_second","requests_per_second"],
  (.[] | [.path,.items,.concurrency,.mean_ms,.p50_ms,.p95_ms,.p99_ms,.items_per_second,.requests_per_second]) | @csv' \
  "${RESULT_DIR}/comparison.json" >"${RESULT_DIR}/comparison.csv"

printf 'Comparison written to %s\n' "${RESULT_DIR}/comparison.csv"
