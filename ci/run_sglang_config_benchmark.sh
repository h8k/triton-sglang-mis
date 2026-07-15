#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VARIANT=${VARIANT:?Set VARIANT to a short configuration name}
RESULT_ROOT=${RESULT_ROOT:-${PROJECT_ROOT}/artifacts/sglang-config-tuning}
RESULT_DIR=${RESULT_ROOT}/${VARIANT}
PYTHON_BIN=${PYTHON_BIN:-python3}
DIRECT_RPC_ENDPOINT=${DIRECT_RPC_ENDPOINT:-http://localhost:19000}
BENCHMARK_ITEMS=${BENCHMARK_ITEMS:-"10 100 300 500"}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-100}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-10}
BENCHMARK_CONCURRENCY=${BENCHMARK_CONCURRENCY:-8}
MONITOR_PID=""

if [[ -d "${RESULT_DIR}" ]] && [[ -n $(find "${RESULT_DIR}" -mindepth 1 -print -quit) ]]; then
  printf 'Variant result directory must be empty: %s\n' "${RESULT_DIR}" >&2
  exit 1
fi

stop_monitor() {
  if [[ -n "${MONITOR_PID}" ]]; then
    kill "${MONITOR_PID}" >/dev/null 2>&1 || true
    wait "${MONITOR_PID}" >/dev/null 2>&1 || true
    MONITOR_PID=""
  fi
}
trap stop_monitor EXIT

mkdir -p "${RESULT_DIR}/results"
if [[ ! -d "${RESULT_ROOT}/system-snapshot" ]]; then
  PYTHON_BIN="${PYTHON_BIN}" \
    bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
    "${RESULT_ROOT}/system-snapshot"
fi
curl --fail --silent "${DIRECT_RPC_ENDPOINT}/health" >/dev/null
cp "${PROJECT_ROOT}/model_repository/sglang_mis/1/model.json" \
  "${RESULT_DIR}/model.json"
nvidia-smi \
  --query-gpu=timestamp,name,uuid,driver_version,pstate,power.draw,memory.used,memory.total \
  --format=csv >"${RESULT_DIR}/gpu.csv"
nvidia-smi dmon -s pucvmet -d 1 >"${RESULT_DIR}/gpu-dmon.txt" 2>&1 &
MONITOR_PID=$!

PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" \
  "${PROJECT_ROOT}/ci/benchmark_direct_rpc.py" \
  --endpoint "${DIRECT_RPC_ENDPOINT}" \
  --items 300 --requests 1 --warmups 0 --concurrency 1 \
  >"${RESULT_DIR}/prime.json"

for items in ${BENCHMARK_ITEMS}; do
  printf '%s: items=%s concurrency=%s\n' \
    "${VARIANT}" "${items}" "${BENCHMARK_CONCURRENCY}"
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" \
    "${PROJECT_ROOT}/ci/benchmark_direct_rpc.py" \
    --endpoint "${DIRECT_RPC_ENDPOINT}" \
    --items "${items}" --requests "${BENCHMARK_REQUESTS}" \
    --warmups "${BENCHMARK_WARMUPS}" \
    --concurrency "${BENCHMARK_CONCURRENCY}" \
    >"${RESULT_DIR}/results/i${items}.json"
done
stop_monitor

jq -s --arg variant "${VARIANT}" \
  'map(. + {variant: $variant}) | sort_by(.items)' \
  "${RESULT_DIR}"/results/*.json >"${RESULT_DIR}/summary.json"
jq -r '
  ["variant","items","concurrency","mean_ms","p99_ms","requests_per_second","items_per_second","server_engine_mean_ms"],
  (.[] | [
    .variant,
    .items,
    .concurrency,
    .mean_ms,
    .p99_ms,
    .requests_per_second,
    .items_per_second,
    .rpc_timing_ms.server_engine_ms.mean
  ]) | @csv' "${RESULT_DIR}/summary.json" >"${RESULT_DIR}/summary.csv"

cat "${RESULT_DIR}/summary.csv"
