#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RESULT_DIR=${RESULT_DIR:-${PROJECT_ROOT}/artifacts/rpc-benchmark}
PYTHON_BIN=${PYTHON_BIN:-python3}
TRITON_URL=${TRITON_URL:-localhost:18000}
BENCHMARK_ITEMS=${BENCHMARK_ITEMS:-300}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-100}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-10}
BENCHMARK_CONCURRENCIES=${BENCHMARK_CONCURRENCIES:-"1 2 4 8"}

mkdir -p "${RESULT_DIR}"
PYTHON_BIN="${PYTHON_BIN}" \
  bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
  "${RESULT_DIR}/system-snapshot"
nvidia-smi --query-gpu=timestamp,name,uuid,driver_version,pstate,power.draw,clocks.sm,clocks.mem,memory.total --format=csv \
  >"${RESULT_DIR}/gpu.csv"

for concurrency in ${BENCHMARK_CONCURRENCIES}; do
  "${PYTHON_BIN}" "${PROJECT_ROOT}/client.py" \
    --url "${TRITON_URL}" \
    --model sglang_mis_rpc \
    --items "${BENCHMARK_ITEMS}" \
    --requests "${BENCHMARK_REQUESTS}" \
    --warmups "${BENCHMARK_WARMUPS}" \
    --concurrency "${concurrency}" \
    --embedding-format bf16-bits \
    >"${RESULT_DIR}/c${concurrency}.json"
done

jq -s 'sort_by(.concurrency)' "${RESULT_DIR}"/c*.json \
  >"${RESULT_DIR}/summary.json"
jq -r \
  '["concurrency","mean_ms","p50_ms","p95_ms","p99_ms","items_per_second","requests_per_second"],
   (.[] | [.concurrency,.mean_ms,.p50_ms,.p95_ms,.p99_ms,.items_per_second,.requests_per_second]) |
   @csv' \
  "${RESULT_DIR}/summary.json" >"${RESULT_DIR}/summary.csv"
