#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RESULT_DIR=${RESULT_DIR:-${PROJECT_ROOT}/artifacts/rpc-diagnostic}
PYTHON_BIN=${PYTHON_BIN:-python3}
TRITON_URL=${TRITON_URL:-localhost:18000}
DIRECT_RPC_ENDPOINT=${DIRECT_RPC_ENDPOINT:-http://localhost:19000}
BENCHMARK_ITEMS=${BENCHMARK_ITEMS:-"10 50 100 200 300 500"}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-100}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-10}
BENCHMARK_CONCURRENCY=${BENCHMARK_CONCURRENCY:-8}

mkdir -p "${RESULT_DIR}/direct" "${RESULT_DIR}/triton"
PYTHON_BIN="${PYTHON_BIN}" \
  bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
  "${RESULT_DIR}/system-snapshot"
curl --fail --silent "${DIRECT_RPC_ENDPOINT}/health" >/dev/null
curl --fail --silent \
  "http://${TRITON_URL}/v2/models/sglang_mis_rpc/ready" >/dev/null
nvidia-smi \
  --query-gpu=timestamp,name,uuid,driver_version,pstate,power.draw,clocks.sm,clocks.mem,memory.total \
  --format=csv >"${RESULT_DIR}/gpu.csv"

for items in ${BENCHMARK_ITEMS}; do
  printf 'direct RPC: items=%s concurrency=%s\n' \
    "${items}" "${BENCHMARK_CONCURRENCY}"
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" \
    "${PROJECT_ROOT}/ci/benchmark_direct_rpc.py" \
    --endpoint "${DIRECT_RPC_ENDPOINT}" \
    --items "${items}" \
    --requests "${BENCHMARK_REQUESTS}" \
    --warmups "${BENCHMARK_WARMUPS}" \
    --concurrency "${BENCHMARK_CONCURRENCY}" \
    >"${RESULT_DIR}/direct/i${items}.json"

  printf 'Triton proxy: items=%s concurrency=%s\n' \
    "${items}" "${BENCHMARK_CONCURRENCY}"
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" "${PROJECT_ROOT}/client.py" \
    --url "${TRITON_URL}" \
    --model sglang_mis_rpc \
    --items "${items}" \
    --requests "${BENCHMARK_REQUESTS}" \
    --warmups "${BENCHMARK_WARMUPS}" \
    --concurrency "${BENCHMARK_CONCURRENCY}" \
    --embedding-format bf16-bits \
    --request-rpc-timings \
    >"${RESULT_DIR}/triton/i${items}.json"
done

jq -s 'map(. + {path: "direct"}) | sort_by(.items)' \
  "${RESULT_DIR}"/direct/*.json >"${RESULT_DIR}/direct-summary.json"
jq -s 'map(. + {path: "triton"}) | sort_by(.items)' \
  "${RESULT_DIR}"/triton/*.json >"${RESULT_DIR}/triton-summary.json"
jq -s 'add | sort_by(.items, .path)' \
  "${RESULT_DIR}/direct-summary.json" \
  "${RESULT_DIR}/triton-summary.json" >"${RESULT_DIR}/comparison.json"

jq -r '
  ["path","items","concurrency","mean_ms","p99_ms","requests_per_second","items_per_second","rpc_total_mean_ms","rpc_write_mean_ms","rpc_wait_mean_ms","rpc_read_mean_ms","server_decode_mean_ms","server_engine_mean_ms","server_encode_mean_ms","proxy_pre_output_mean_ms"],
  (.[] | [
    .path,
    .items,
    .concurrency,
    .mean_ms,
    .p99_ms,
    .requests_per_second,
    .items_per_second,
    .rpc_timing_ms.rpc_total_ms.mean,
    .rpc_timing_ms.rpc_request_write_ms.mean,
    .rpc_timing_ms.rpc_response_wait_ms.mean,
    .rpc_timing_ms.rpc_response_read_ms.mean,
    .rpc_timing_ms.server_read_decode_ms.mean,
    .rpc_timing_ms.server_engine_ms.mean,
    .rpc_timing_ms.server_encode_ms.mean,
    (.rpc_timing_ms.proxy_pre_output_ms.mean // 0)
  ]) | @csv' "${RESULT_DIR}/comparison.json" \
  >"${RESULT_DIR}/comparison.csv"

cat "${RESULT_DIR}/comparison.csv"
