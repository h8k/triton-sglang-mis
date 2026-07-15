#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RESULT_DIR=${RESULT_DIR:-${PROJECT_ROOT}/artifacts/mixed-items-benchmark}
PYTHON_BIN=${PYTHON_BIN:-python3}
TRITON_URL=${TRITON_URL:-localhost:18000}
BENCHMARK_REQUESTS=${BENCHMARK_REQUESTS:-1000}
BENCHMARK_WARMUPS=${BENCHMARK_WARMUPS:-50}
BENCHMARK_CONCURRENCIES=${BENCHMARK_CONCURRENCIES:-"1 2 4 8"}
ITEM_QUANTILES=${ITEM_QUANTILES:-"0:2,0.25:50,0.5:150,0.75:200,0.99:350,1:500"}

if [[ -d "${RESULT_DIR}" ]] && [[ -n $(find "${RESULT_DIR}" -mindepth 1 -print -quit) ]]; then
  printf 'RESULT_DIR must be empty: %s\n' "${RESULT_DIR}" >&2
  exit 1
fi
mkdir -p "${RESULT_DIR}"
PYTHON_BIN="${PYTHON_BIN}" \
  bash "${PROJECT_ROOT}/ci/collect_system_snapshot.sh" \
  "${RESULT_DIR}/system-snapshot"
curl --fail --silent \
  "http://${TRITON_URL}/v2/models/sglang_mis_rpc/ready" >/dev/null

for concurrency in ${BENCHMARK_CONCURRENCIES}; do
  printf 'production-mixed: concurrency=%s requests=%s\n' \
    "${concurrency}" "${BENCHMARK_REQUESTS}"
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" \
    "${PROJECT_ROOT}/ci/benchmark_mixed_items.py" \
    --url "${TRITON_URL}" \
    --profile production-mixed \
    --item-quantiles "${ITEM_QUANTILES}" \
    --requests "${BENCHMARK_REQUESTS}" \
    --warmups "${BENCHMARK_WARMUPS}" \
    --concurrency "${concurrency}" \
    >"${RESULT_DIR}/c${concurrency}.json"
done

jq -s 'sort_by(.profile, .concurrency)' \
  "${RESULT_DIR}"/c*.json >"${RESULT_DIR}/summary.json"
jq -r '
  ["profile","concurrency","mean_items","mean_ms","p50_ms","p95_ms","p99_ms","requests_per_second","items_per_second"],
  (.[] | [
    .profile,
    .concurrency,
    .actual_items.mean,
    .latency_ms.mean,
    .latency_ms.p50,
    .latency_ms.p95,
    .latency_ms.p99,
    .requests_per_second,
    .items_per_second
  ]) | @csv' "${RESULT_DIR}/summary.json" >"${RESULT_DIR}/summary.csv"

cat "${RESULT_DIR}/summary.csv"
